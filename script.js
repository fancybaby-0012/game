import { FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";

const BASE_PATH = import.meta.env.BASE_URL || "/";
const SLAP_COOLDOWN_MS = 320;
const ARM_VISIBILITY_THRESHOLD = 0.35;
const HAND_HISTORY_LIMIT = 6;
const CALIBRATION_MIN_SAMPLES = 18;
const CALIBRATION_TIMEOUT_MS = 4200;
const CALIBRATION_SPREAD_X = 0.24;
const CALIBRATION_SPREAD_Y = 0.16;
const DEFAULT_MAPPING_BOUNDS = {
  minX: 0.18,
  maxX: 0.82,
  minY: 0.16,
  maxY: 0.88,
};

// 打地鼠关卡参数
const ROUND_DURATION_S = 30; // 每局倒计时秒数
const GOAL_SCORE = 30; // 通关所需分数
const SPAWN_INTERVAL_MIN_MS = 420; // 两次冒出之间的最短间隔
const SPAWN_INTERVAL_MAX_MS = 900; // 两次冒出之间的最长间隔
const HAMSTER_STAY_MIN_MS = 1000; // 仓鼠停留最短时间（1秒）
const HAMSTER_STAY_MAX_MS = 3000; // 仓鼠停留最长时间（3秒）
const MULTI_SPAWN_CHANCE = 0.28; // 一次同时冒出多只的概率
// 仓鼠类型权重（普通最多，陷阱较少）
const HAMSTER_TYPES = [
  { type: "normal", weight: 50, hits: 1 },
  { type: "gold", weight: 16, hits: 1 },
  { type: "armor", weight: 18, hits: 2 },
  { type: "fakecat", weight: 16, hits: 1 },
];
const TYPE_CLASS = {
  normal: "board-target--normal",
  gold: "board-target--gold",
  armor: "board-target--armor",
  fakecat: "board-target--fakecat",
};

const phoneFrame = document.querySelector(".phone-frame");
const screens = document.querySelectorAll("[data-screen]");
const homeScreen = document.querySelector('[data-screen="home"]');
const gameScreen = document.querySelector('[data-screen="game"]');
const board = document.querySelector(".board");
const modeDock = document.querySelector(".mode-dock");
const modeButtons = document.querySelectorAll("[data-mode]");
const modeText = document.querySelector("[data-mode-text]");
const enterGameButton = document.querySelector("[data-enter-game]");
const exitGameButton = document.querySelector("[data-exit-game]");
const pauseButton = document.querySelector("[data-pause]");
const pauseLabel = document.querySelector("[data-pause-label]");
const comboBurst = document.querySelector("[data-combo-burst]");
const targets = document.querySelectorAll("[data-target]");
const resultOverlay = document.querySelector("[data-result-overlay]");
const resultCard = document.querySelector("[data-result-card]");
const resultMascot = document.querySelector("[data-result-mascot]");
const resultKicker = document.querySelector("[data-result-kicker]");
const resultTitle = document.querySelector("[data-result-title]");
const resultCopy = document.querySelector("[data-result-copy]");
const resultProgress = document.querySelector("[data-result-progress]");
const resultFish = document.querySelector("[data-result-fish]");
const resultCombo = document.querySelector("[data-result-combo]");
const resultPrimaryButton = document.querySelector("[data-result-primary]");
const resultHomeButton = document.querySelector("[data-result-home]");

const cameraPanel = document.querySelector("[data-camera-panel]");
const cameraVideo = document.querySelector("[data-camera-video]");
const cameraOverlay = document.querySelector("[data-camera-overlay]");
const cameraStatus = document.querySelector("[data-camera-status]");
const cameraHands = document.querySelector("[data-camera-hands]");
const cameraArms = document.querySelector("[data-camera-arms]");
const cameraTip = document.querySelector("[data-camera-tip]");
const trackingButtons = document.querySelectorAll("[data-tracking-mode]");
const calibrationBadge = document.querySelector("[data-calibration-badge]");
const calibrationText = document.querySelector("[data-calibration-text]");
const calibrationSteps = document.querySelectorAll("[data-calibration-step]");

const captureArea = document.querySelector("[data-capture-area]");
const captureVideo = document.querySelector("[data-capture-video]");
const captureOverlay = document.querySelector("[data-capture-overlay]");
const captureHint = document.querySelector("[data-capture-hint]");
const captureCells = Array.from(document.querySelectorAll("[data-capture-cell]"));
const captureContext = captureOverlay?.getContext("2d");

const cameraContext = cameraOverlay?.getContext("2d");

const statNodes = {
  combo: document.querySelectorAll('[data-stat="combo"]'),
  defeated: document.querySelectorAll('[data-stat="defeated"]'),
  bestLevel: document.querySelectorAll('[data-stat="best-level"]'),
  fish: document.querySelectorAll('[data-stat="fish"]'),
  goal: document.querySelectorAll('[data-stat="goal"]'),
  time: document.querySelectorAll('[data-stat="time"]'),
  score: document.querySelectorAll('[data-stat="score"]'),
  goalScore: document.querySelectorAll('[data-stat="goal-score"]'),
};

const modeCopy = {
  pointer: "当前为指针模式，适合鼠标和触屏直接游玩。",
  camera: "当前为控制模式，可选择仅手部或手部加小臂，点击后会打开棋盘并自动校准挥击范围。",
};

const state = {
  paused: false,
  result: null,
  mode: "pointer",
  combo: 0,
  defeated: 0,
  bestLevel: 88,
  goal: 12,
  fish: 2850,
  lives: 3,
  score: 0,
  goalScore: GOAL_SCORE,
  timeLeft: ROUND_DURATION_S,
  running: false,
  immersive: false,
};

// 关卡运行时：计时器与当前冒出的仓鼠
const round = {
  countdownId: 0,
  spawnId: 0,
  lastTickAt: 0,
  active: new Map(), // button -> { type, hits, stayMs, shownAt, remainingMs, retreatId }
};

const cameraState = {
  active: false,
  sessionId: 0,
  rafId: 0,
  stream: null,
  lastVideoTime: -1,
  visionReady: null,
  handLandmarker: null,
  poseLandmarker: null,
  handMotion: new Map(),
  targetZones: [],
  slotZones: [],
  trackingMode: "hand",
  calibrationPhase: "idle",
  calibrated: false,
  calibrationStartedAt: 0,
  calibrationSamples: [],
  mappingBounds: null,
  boardBounds: null,
  lastMappedImpact: null,
};

function assetUrl(path) {
  const cleanPath = path.replace(/^\/+/, "");
  return new URL(cleanPath, `${window.location.origin}${BASE_PATH}`).toString();
}

function formatFish(value) {
  return new Intl.NumberFormat("zh-CN").format(value);
}

function setNodeText(nodes, value) {
  nodes.forEach((node) => {
    node.textContent = value;
  });
}

function isGameScreenActive() {
  return Boolean(gameScreen && !gameScreen.hidden && gameScreen.classList.contains("is-active"));
}

function hasActiveBoard() {
  return Boolean(board && isGameScreenActive());
}

function setPaused(nextPaused) {
  const wasPaused = state.paused;
  state.paused = nextPaused;
  phoneFrame?.classList.toggle("is-paused", state.paused);

  if (pauseLabel) {
    pauseLabel.textContent = state.paused ? "继续" : "暂停";
  }

  if (!state.running) {
    return;
  }

  if (nextPaused && !wasPaused) {
    // 暂停：冻结冒出循环与每只仓鼠的剩余停留时间
    if (round.spawnId) {
      window.clearTimeout(round.spawnId);
      round.spawnId = 0;
    }
    const now = Date.now();
    round.active.forEach((entry, button) => {
      if (entry.retreatId) {
        window.clearTimeout(entry.retreatId);
        entry.retreatId = 0;
      }
      entry.remainingMs = Math.max(0, entry.remainingMs - (now - entry.shownAt));
    });
  } else if (!nextPaused && wasPaused) {
    // 继续：恢复剩余停留时间与冒出循环
    const now = Date.now();
    round.active.forEach((entry, button) => {
      entry.shownAt = now;
      entry.retreatId = window.setTimeout(() => retreatTarget(button), entry.remainingMs);
    });
    if (!round.spawnId) {
      const nextDelay = SPAWN_INTERVAL_MIN_MS + Math.random() * (SPAWN_INTERVAL_MAX_MS - SPAWN_INTERVAL_MIN_MS);
      round.spawnId = window.setTimeout(scheduleSpawn, nextDelay);
    }
  }
}

function updateCameraTipForScreen() {
  if (state.mode !== "camera") {
    return;
  }

  const trackingLabel = cameraState.trackingMode === "hand" ? "仅识别手部" : "识别手部 + 小臂";

  if (!hasActiveBoard()) {
    setCameraTip(`控制模式已启动，当前为${trackingLabel}预览。打开棋盘后会自动锁定 3x3 地洞并学习你的挥击范围。`);
    return;
  }

  if (cameraState.calibrationPhase === "board") {
    setCameraTip("正在锁定地洞布局，请保持设备稳定，稍后会自动进入挥击范围学习。");
    return;
  }

  if (cameraState.calibrationPhase === "sweep") {
    setCameraTip(
      `请把${cameraState.trackingMode === "hand" ? "手" : "手和小臂"}保持在镜头内，沿着九宫格区域左右扫过，再向下拍一下完成校准。`,
    );
    return;
  }

  setCameraTip("校准完成，挥掌落点会按你的活动范围映射到最近的地洞。");
}

function enterImmersive() {
  // 沉浸模式：收起底部摄像头控制面板，让关卡铺满屏幕。
  // 注意：仅隐藏面板 UI，摄像头视频流与识别循环(processCameraFrame)继续在后台运行。
  state.immersive = true;
  phoneFrame?.classList.add("is-immersive");
}

function exitImmersive() {
  state.immersive = false;
  phoneFrame?.classList.remove("is-immersive");
}

function updateModeDockVisibility(screenName) {
  if (!modeDock) {
    return;
  }
  const name = screenName || (homeScreen?.classList.contains("is-active") ? "home" : "game");
  // 控制模式面板只服务于“选摄像头模式”：首页常驻，或已处于摄像头模式时显示。
  // 指针模式进入游戏关卡后不再跳出该面板。
  const shouldShow = name === "home" || state.mode === "camera";
  modeDock.hidden = !shouldShow;
}

function setScreen(name) {
  screens.forEach((screen) => {
    const isActive = screen.dataset.screen === name;
    screen.hidden = !isActive;
    screen.classList.toggle("is-active", isActive);
  });

  // 控制模式面板只服务于“摄像头模式”：仅在首页、或处于摄像头模式时出现。
  // 指针模式进入游戏关卡后不再跳出该面板。
  updateModeDockVisibility(name);

  if (name === "home") {
    hideResultOverlay();
    setPaused(false);
    state.running = false;
    stopRoundTimers();
    exitImmersive();
    resetTargets();
    cameraState.targetZones = [];
    cameraState.slotZones = [];
    cameraState.boardBounds = null;
    resetCalibration("idle");
  } else if (name === "game") {
    if (state.mode === "camera") {
      // 摄像头模式：直接开局，老鼠正常冒出；玩家把手挥到对应视频格即可命中
      resetRound();
      window.requestAnimationFrame(() => {
        updateTargetZones();
      });
      if (cameraState.active) {
        showCaptureArea();
      }
    } else {
      resetRound();
      window.requestAnimationFrame(() => {
        updateTargetZones();
      });
    }
  }

  updateCameraTipForScreen();
}

function updateProgress() {
  const fill = document.querySelector("[data-progress]");
  if (!fill) {
    return;
  }

  const ratio = Math.max(0, Math.min(1, state.defeated / state.goal));
  fill.style.width = `${ratio * 100}%`;
}

function updateLives() {
  const rail = document.querySelector(".hearts-rail");
  const hearts = document.querySelectorAll(".heart-chip");

  hearts.forEach((heart, index) => {
    heart.style.opacity = index < state.lives ? "1" : "0.18";
    heart.style.filter = index < state.lives ? "none" : "grayscale(1)";
  });

  if (rail) {
    rail.setAttribute("aria-label", `剩余生命 ${state.lives}`);
  }
}

function updateStats() {
  setNodeText(statNodes.combo, `x${state.combo}`);
  setNodeText(statNodes.defeated, String(state.defeated));
  setNodeText(statNodes.bestLevel, String(state.bestLevel));
  setNodeText(statNodes.goal, String(state.goal));
  setNodeText(statNodes.fish, formatFish(state.fish));
  setNodeText(statNodes.time, String(Math.max(0, Math.ceil(state.timeLeft))));
  setNodeText(statNodes.score, String(state.score));
  setNodeText(statNodes.goalScore, `/${state.goalScore}`);

  updateProgress();
  updateLives();
}

function clearTarget(button) {
  const entry = round.active.get(button);
  if (entry?.retreatId) {
    window.clearTimeout(entry.retreatId);
  }
  round.active.delete(button);

  button.classList.remove("is-up", "is-hit");
  button.classList.add("is-retreating");
  button.dataset.target = "empty";
  button.setAttribute("aria-label", "地洞");

  window.setTimeout(() => {
    // 若这个洞已经重新冒出了仓鼠，则不要清理它的类
    if (round.active.has(button)) {
      return;
    }
    button.classList.remove(
      "is-retreating",
      "board-target--normal",
      "board-target--gold",
      "board-target--armor",
      "board-target--fakecat",
    );
    button.classList.add("is-empty");
  }, 220);
}

function resetTargets() {
  round.active.forEach((entry) => {
    if (entry.retreatId) {
      window.clearTimeout(entry.retreatId);
    }
  });
  round.active.clear();

  targets.forEach((button) => {
    button.classList.remove(
      "is-hit",
      "is-up",
      "is-retreating",
      "board-target--normal",
      "board-target--gold",
      "board-target--armor",
      "board-target--fakecat",
    );
    button.classList.add("is-empty");
    button.dataset.target = "empty";
    button.dataset.hitsLeft = "2";
    button.setAttribute("aria-label", "地洞");
    button.querySelectorAll(".armor-pip").forEach((pip) => {
      pip.classList.add("is-active");
    });
  });
}

function hideResultOverlay() {
  state.result = null;

  if (!resultOverlay) {
    return;
  }

  resultOverlay.hidden = true;
  resultOverlay.classList.remove("result-overlay--success", "result-overlay--failure");
}

function showResultOverlay(type) {
  if (!resultOverlay) {
    return;
  }

  state.result = type;
  setPaused(true);

  const isSuccess = type === "success";
  const content = isSuccess
    ? {
        className: "result-overlay--success",
        mascot: "./页面图片/素材/抠图成品/成功笑-抠图.png",
        kicker: "守卫成功",
        title: "鱼仓保住啦！",
        copy: "猫猫拳精准出击，仓鼠小队暂时撤退。下一关会更热闹。",
        primary: "下一关",
      }
    : {
        className: "result-overlay--failure",
        mascot: "./页面图片/素材/抠图成品/失败哭泣-抠图.png",
        kicker: "守卫失败",
        title: "鱼干被偷走了...",
        copy: "别难过，哭哭猫已经准备好再试一次。避开陷阱猫就能翻盘。",
        primary: "再来一次",
      };

  resultOverlay.hidden = false;
  resultOverlay.classList.remove("result-overlay--success", "result-overlay--failure");
  resultOverlay.classList.add(content.className);

  if (resultMascot) {
    resultMascot.src = content.mascot;
  }

  if (resultKicker) {
    resultKicker.textContent = content.kicker;
  }

  if (resultTitle) {
    resultTitle.textContent = content.title;
  }

  if (resultCopy) {
    resultCopy.textContent = content.copy;
  }

  if (resultProgress) {
    resultProgress.textContent = `进度 ${state.defeated}/${state.goal}`;
  }

  if (resultFish) {
    resultFish.textContent = `鱼干 ${formatFish(state.fish)}`;
  }

  if (resultCombo) {
    resultCombo.textContent = `连击 x${state.combo}`;
  }

  if (resultPrimaryButton) {
    resultPrimaryButton.textContent = content.primary;
  }

  resultCard?.focus();
}

function stopRoundTimers() {
  if (round.countdownId) {
    window.clearInterval(round.countdownId);
    round.countdownId = 0;
  }
  if (round.spawnId) {
    window.clearTimeout(round.spawnId);
    round.spawnId = 0;
  }
  round.active.forEach((entry) => {
    if (entry.retreatId) {
      window.clearTimeout(entry.retreatId);
    }
  });
}

function pickHamsterType() {
  const totalWeight = HAMSTER_TYPES.reduce((sum, item) => sum + item.weight, 0);
  let roll = Math.random() * totalWeight;
  for (const item of HAMSTER_TYPES) {
    roll -= item.weight;
    if (roll <= 0) {
      return item;
    }
  }
  return HAMSTER_TYPES[0];
}

function retreatTarget(button) {
  // 仓鼠停留超时，自动缩回（未被击中）
  clearTarget(button);
}

function spawnHamster(button) {
  const config = pickHamsterType();
  const stayMs = HAMSTER_STAY_MIN_MS + Math.random() * (HAMSTER_STAY_MAX_MS - HAMSTER_STAY_MIN_MS);

  button.classList.remove("is-empty", "is-retreating", "is-hit");
  button.classList.add(TYPE_CLASS[config.type], "is-up");
  button.dataset.target = config.type;
  button.dataset.hitsLeft = String(config.hits);
  button.setAttribute(
    "aria-label",
    config.type === "fakecat" ? "危险仓鼠陷阱" : config.type === "gold" ? "黄金仓鼠" : config.type === "armor" ? "护甲仓鼠" : "普通仓鼠",
  );
  button.querySelectorAll(".armor-pip").forEach((pip) => pip.classList.add("is-active"));

  const retreatId = window.setTimeout(() => retreatTarget(button), stayMs);
  round.active.set(button, { type: config.type, stayMs, shownAt: Date.now(), remainingMs: stayMs, retreatId });
}

function scheduleSpawn() {
  if (!state.running) {
    return;
  }

  const idleButtons = Array.from(targets).filter((button) => !round.active.has(button));
  if (idleButtons.length) {
    // 大多数时候单只冒出，偶尔同时 2-3 只
    let count = 1;
    if (Math.random() < MULTI_SPAWN_CHANCE) {
      count = 2 + (Math.random() < 0.4 ? 1 : 0);
    }
    count = Math.min(count, idleButtons.length);

    for (let i = 0; i < count; i += 1) {
      const index = Math.floor(Math.random() * idleButtons.length);
      const [button] = idleButtons.splice(index, 1);
      spawnHamster(button);
    }
  }

  const nextDelay = SPAWN_INTERVAL_MIN_MS + Math.random() * (SPAWN_INTERVAL_MAX_MS - SPAWN_INTERVAL_MIN_MS);
  round.spawnId = window.setTimeout(scheduleSpawn, nextDelay);
}

function tickCountdown() {
  if (state.paused || state.result || !state.running) {
    return;
  }

  state.timeLeft = Math.max(0, state.timeLeft - 1);
  updateStats();

  if (state.timeLeft <= 0) {
    endRound();
  }
}

function startRound() {
  stopRoundTimers();
  resetTargets();

  state.running = true;
  round.lastTickAt = Date.now();

  // 摄像头模式：开局即进入沉浸，收起底部“控制模式”面板，让关卡铺满
  if (state.mode === "camera") {
    enterImmersive();
  }

  round.countdownId = window.setInterval(tickCountdown, 1000);
  const firstDelay = SPAWN_INTERVAL_MIN_MS + Math.random() * (SPAWN_INTERVAL_MAX_MS - SPAWN_INTERVAL_MIN_MS);
  round.spawnId = window.setTimeout(scheduleSpawn, firstDelay);
}

function endRound() {
  if (state.result) {
    return;
  }

  state.running = false;
  stopRoundTimers();
  // 摄像头模式：保持沉浸（收起底部“控制模式”面板），结算页不再弹出控制面板。
  // 指针模式才退出沉浸。
  if (state.mode !== "camera") {
    exitImmersive();
  }
  resetTargets();

  state.bestLevel = Math.max(state.bestLevel, state.score);
  showResultOverlay(state.score >= state.goalScore ? "success" : "failure");
}

function prepareRound() {
  state.combo = 0;
  state.defeated = 0;
  state.lives = 3;
  state.score = 0;
  state.timeLeft = ROUND_DURATION_S;
  state.goalScore = GOAL_SCORE;
  state.result = null;

  exitImmersive();
  hideResultOverlay();
  resetTargets();
  updateStats();
  setPaused(false);
}

function resetRound() {
  prepareRound();

  if (state.mode === "camera") {
    // 摄像头模式：不自动开局，显示底部“控制模式”面板，等用户点击“开始关卡 1”
    state.running = false;
    stopRoundTimers();
    exitImmersive();
    updateCalibrationUi();
  } else {
    startRound();
  }
}

function checkRoundResult() {
  if (state.result) {
    return;
  }

  if (state.score >= state.goalScore) {
    endRound();
  }
}

function pulseCombo() {
  if (!comboBurst) {
    return;
  }

  comboBurst.classList.remove("is-pulsing");
  window.requestAnimationFrame(() => {
    comboBurst.classList.add("is-pulsing");
  });
}

// ===== 命中反馈：飘字 + 音效 =====
let audioCtx = null;

function playHitSound(tone) {
  try {
    if (!audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) {
        return;
      }
      audioCtx = new Ctx();
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }

    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();

    // 普通/金/盔甲：清脆上扬音；假猫：低沉提示音
    if (tone === "fakecat") {
      osc.type = "square";
      osc.frequency.setValueAtTime(180, now);
      osc.frequency.exponentialRampToValueAtTime(90, now + 0.18);
    } else {
      osc.type = "triangle";
      osc.frequency.setValueAtTime(tone === "gold" ? 660 : 520, now);
      osc.frequency.exponentialRampToValueAtTime(tone === "gold" ? 990 : 780, now + 0.12);
    }

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.22, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.22);

    osc.connect(gain).connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + 0.24);
  } catch {
    // 音频不可用时静默忽略
  }
}

function spawnScorePopup(host, text, tone) {
  if (!host) {
    return;
  }
  const pop = document.createElement("span");
  pop.className = `score-pop score-pop--${tone}`;
  pop.textContent = text;
  host.appendChild(pop);
  window.setTimeout(() => pop.remove(), 760);
}

function hitTarget(button) {
  if (state.paused || state.result || !button || !isGameScreenActive() || !state.running) {
    return;
  }

  // 只有已经冒出来的仓鼠才能被打中
  if (!round.active.has(button)) {
    return;
  }

  const type = button.dataset.target;

  button.classList.remove("is-hit");
  window.requestAnimationFrame(() => {
    button.classList.add("is-hit");
  });

  const slot = button.closest(".board-slot") || button;

  if (type === "gold") {
    state.fish += 3;
    state.score += 3;
    state.defeated += 1;
    state.combo += 1;
    pulseCombo();
    spawnScorePopup(slot, "+3", "gold");
    playHitSound("gold");
    clearTarget(button);
  } else if (type === "normal") {
    state.fish += 1;
    state.score += 1;
    state.defeated += 1;
    state.combo += 1;
    pulseCombo();
    spawnScorePopup(slot, "+1", "normal");
    playHitSound("normal");
    clearTarget(button);
  } else if (type === "armor") {
    const hitsLeft = Number(button.dataset.hitsLeft || "2");
    const nextHits = Math.max(0, hitsLeft - 1);
    button.dataset.hitsLeft = String(nextHits);

    const pips = button.querySelectorAll(".armor-pip");
    pips.forEach((pip, index) => {
      pip.classList.toggle("is-active", index < nextHits);
    });

    if (nextHits === 0) {
      state.fish += 2;
      state.score += 2;
      state.defeated += 1;
      state.combo += 1;
      pulseCombo();
      spawnScorePopup(slot, "+2", "armor");
      playHitSound("armor");
      clearTarget(button);
    } else {
      spawnScorePopup(slot, "再来一拳!", "armor");
      playHitSound("armor");
    }
  } else if (type === "fakecat") {
    // 打中陷阱：扣分并清空连击
    state.score = Math.max(0, state.score - 2);
    state.combo = 0;
    spawnScorePopup(slot, "-2", "fakecat");
    playHitSound("fakecat");
    clearTarget(button);
  }

  updateStats();
  checkRoundResult();
}

function setCameraLabels(statusText, handsText, armsText) {
  if (cameraStatus) {
    cameraStatus.textContent = statusText;
  }

  if (cameraHands) {
    cameraHands.textContent = handsText;
  }

  if (cameraArms) {
    cameraArms.textContent = armsText;
  }
}

function setCameraTip(text) {
  if (cameraTip) {
    cameraTip.textContent = text;
  }
}

function describeCameraError(error) {
  if (!(error instanceof Error)) {
    return "摄像头启动失败，请检查权限。";
  }

  if (error.name === "NotAllowedError" || /permission|denied/i.test(error.message)) {
    return "摄像头权限被拒绝，请在浏览器里允许访问后重试。";
  }

  if (error.name === "NotFoundError") {
    return "没有检测到可用摄像头，请检查设备连接。";
  }

  if (error.name === "NotReadableError") {
    return "摄像头可能正被其他应用占用，请关闭后重试。";
  }

  return error.message || "摄像头启动失败，请检查权限。";
}

function clearOverlay() {
  if (!cameraContext || !cameraOverlay) {
    return;
  }

  cameraContext.clearRect(0, 0, cameraOverlay.width, cameraOverlay.height);
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function drawRoundedRect(context, x, y, width, height, radius) {
  const safeRadius = Math.min(radius, width / 2, height / 2);

  context.beginPath();
  context.moveTo(x + safeRadius, y);
  context.arcTo(x + width, y, x + width, y + height, safeRadius);
  context.arcTo(x + width, y + height, x, y + height, safeRadius);
  context.arcTo(x, y + height, x, y, safeRadius);
  context.arcTo(x, y, x + width, y, safeRadius);
  context.closePath();
}

function createMappingBounds(minX, maxX, minY, maxY) {
  let left = clamp(minX - 0.07, 0.02, 0.9);
  let right = clamp(maxX + 0.07, 0.1, 0.98);
  let top = clamp(minY - 0.06, 0.02, 0.84);
  let bottom = clamp(maxY + 0.12, 0.18, 0.98);

  if (right - left < 0.34) {
    const center = (left + right) / 2;
    left = clamp(center - 0.17, 0.02, 0.64);
    right = clamp(center + 0.17, 0.36, 0.98);
  }

  if (bottom - top < 0.38) {
    const center = (top + bottom) / 2;
    top = clamp(center - 0.19, 0.02, 0.6);
    bottom = clamp(center + 0.19, 0.4, 0.98);
  }

  return {
    minX: left,
    maxX: right,
    minY: top,
    maxY: bottom,
  };
}

function updateCalibrationUi() {
  const boardActive = hasActiveBoard();
  const phase = cameraState.calibrationPhase;
  const ready = cameraState.calibrated;
  const badgeTone = ready ? "is-done" : boardActive ? "is-active" : "is-warning";

  if (calibrationBadge) {
    // 9 格视频与 9 洞一一对应，无需 sweep 校准；摄像头开启且未在关卡中即可开始
    const canStart = boardActive && cameraState.active && !state.running && !state.result;
    calibrationBadge.textContent = state.running
      ? "进行中"
      : canStart
        ? "开始关卡 1"
        : "等待摄像头";
    calibrationBadge.classList.remove("is-active", "is-done", "is-warning");
    calibrationBadge.classList.add(canStart ? "is-active" : "is-warning");
    calibrationBadge.classList.toggle("is-clickable", canStart);
    calibrationBadge.disabled = !canStart;
  }

  if (calibrationText) {
    calibrationText.textContent = !boardActive
      ? "进入游戏后，把手挥到对应的九宫格视频格即可打中老鼠。"
      : state.running
        ? "关卡进行中，把手挥到亮起的视频格命中老鼠。"
        : "摄像头已就绪，点击“开始关卡 1”开始游戏。";
  }

  calibrationSteps.forEach((node) => {
    const step = node.dataset.calibrationStep;
    const isBoardDone = boardActive && (phase === "sweep" || phase === "ready");
    const isSweepDone = boardActive && phase === "ready";
    const isActive =
      (step === "board" && boardActive && phase === "board") ||
      (step === "sweep" && phase === "sweep") ||
      (step === "ready" && phase === "ready");
    const isDone = (step === "board" && isBoardDone) || (step === "sweep" && isSweepDone) || ready;

    node.classList.toggle("is-active", isActive);
    node.classList.toggle("is-done", isDone);
  });

  updateCameraTipForScreen();
}

function resetCalibration(nextPhase = hasActiveBoard() ? "board" : "idle") {
  cameraState.calibrationPhase = nextPhase;
  cameraState.calibrated = false;
  cameraState.calibrationStartedAt = performance.now();
  cameraState.calibrationSamples = [];
  cameraState.mappingBounds = null;
  cameraState.lastMappedImpact = null;

  if (nextPhase === "board") {
    collectTargetZones();
    if (cameraState.boardBounds && cameraState.slotZones.length) {
      cameraState.calibrationPhase = "sweep";
      cameraState.calibrationStartedAt = performance.now();
    }
  }

  updateCalibrationUi();
}

function syncOverlaySize() {
  if (!cameraOverlay || !cameraVideo) {
    return;
  }

  const width = cameraVideo.videoWidth || 0;
  const height = cameraVideo.videoHeight || 0;

  if (!width || !height) {
    return;
  }

  if (cameraOverlay.width !== width || cameraOverlay.height !== height) {
    cameraOverlay.width = width;
    cameraOverlay.height = height;
  }
}

function collectTargetZones() {
  if (!hasActiveBoard()) {
    cameraState.targetZones = [];
    cameraState.slotZones = [];
    cameraState.boardBounds = null;
    return [];
  }

  const boardRect = board.getBoundingClientRect();
  if (!boardRect.width || !boardRect.height) {
    cameraState.targetZones = [];
    return [];
  }

  cameraState.slotZones = Array.from(board.querySelectorAll(".board-slot")).map((slot) => {
    const rect = slot.getBoundingClientRect();
    const left = (rect.left - boardRect.left) / boardRect.width;
    const right = (rect.right - boardRect.left) / boardRect.width;
    const top = (rect.top - boardRect.top) / boardRect.height;
    const bottom = (rect.bottom - boardRect.top) / boardRect.height;

    return {
      centerX: (left + right) / 2,
      centerY: (top + bottom) / 2,
      left,
      right,
      top,
      bottom,
    };
  });

  cameraState.targetZones = Array.from(targets).map((button) => {
    const rect = button.getBoundingClientRect();
    const left = (rect.left - boardRect.left) / boardRect.width;
    const right = (rect.right - boardRect.left) / boardRect.width;
    const top = (rect.top - boardRect.top) / boardRect.height;
    const bottom = (rect.bottom - boardRect.top) / boardRect.height;

    return {
      button,
      centerX: (left + right) / 2,
      centerY: (top + bottom) / 2,
      left: Math.max(0, left - 0.07),
      right: Math.min(1, right + 0.07),
      top: Math.max(0, top - 0.09),
      bottom: Math.min(1, bottom + 0.09),
    };
  });

  const zonesForBounds = cameraState.slotZones.length ? cameraState.slotZones : cameraState.targetZones;
  cameraState.boardBounds = zonesForBounds.length
    ? {
        left: Math.max(0, Math.min(...zonesForBounds.map((zone) => zone.left)) - 0.02),
        right: Math.min(1, Math.max(...zonesForBounds.map((zone) => zone.right)) + 0.02),
        top: Math.max(0, Math.min(...zonesForBounds.map((zone) => zone.top)) - 0.02),
        bottom: Math.min(1, Math.max(...zonesForBounds.map((zone) => zone.bottom)) + 0.02),
      }
    : null;

  if (cameraState.boardBounds) {
    cameraState.boardBounds.width = cameraState.boardBounds.right - cameraState.boardBounds.left;
    cameraState.boardBounds.height = cameraState.boardBounds.bottom - cameraState.boardBounds.top;
  }

  return cameraState.targetZones;
}

function updateTargetZones() {
  if (state.mode === "camera" && hasActiveBoard()) {
    collectTargetZones();
    return;
  }

  cameraState.targetZones = [];
}

function waitForVideoReady(video) {
  if (video.readyState >= 1 && video.videoWidth > 0 && video.videoHeight > 0) {
    return Promise.resolve();
  }

  return new Promise((resolve) => {
    const handleReady = () => {
      video.removeEventListener("loadedmetadata", handleReady);
      resolve();
    };

    video.addEventListener("loadedmetadata", handleReady, { once: true });
  });
}

async function ensureVisionTasksReady() {
  if (cameraState.visionReady) {
    return cameraState.visionReady;
  }

  cameraState.visionReady = (async () => {
    const vision = await FilesetResolver.forVisionTasks(assetUrl("wasm"));

    cameraState.handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: assetUrl("models/hand_landmarker.task"),
      },
      runningMode: "video",
      numHands: 2,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.5,
    });

    cameraState.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: assetUrl("models/pose_landmarker_lite.task"),
      },
      runningMode: "video",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  })().catch((error) => {
    cameraState.visionReady = null;
    throw error;
  });

  return cameraState.visionReady;
}

function stopCameraTracks() {
  if (!cameraState.stream) {
    return;
  }

  cameraState.stream.getTracks().forEach((track) => {
    track.stop();
  });
  cameraState.stream = null;
}

function stopCameraMode() {
  cameraState.active = false;
  cameraState.sessionId += 1;
  cameraState.lastVideoTime = -1;
  cameraState.handMotion.clear();

  if (cameraState.rafId) {
    window.cancelAnimationFrame(cameraState.rafId);
    cameraState.rafId = 0;
  }

  stopCameraTracks();

  if (cameraVideo) {
    cameraVideo.pause();
    cameraVideo.srcObject = null;
  }

  clearOverlay();
  hideCaptureArea();
  resetCalibration("idle");
  setCameraLabels("摄像头待启动", "手部: 未检测", "小臂: 未检测");
  setCameraTip("切到控制模式后，会打开摄像头并进入挥掌校准。");
}

function beginControlCalibration() {
  if (!isGameScreenActive()) {
    setScreen("game");
  }

  // 切到摄像头模式时，先停掉可能正在进行的关卡，等校准完成再由用户开始
  state.running = false;
  stopRoundTimers();
  resetTargets();

  window.requestAnimationFrame(() => {
    updateTargetZones();

    if (state.mode !== "camera") {
      return;
    }

    resetCalibration(hasActiveBoard() ? "board" : "idle");
    updateCameraTipForScreen();
  });
}

function getPalmPoint(landmarks) {
  if (!landmarks?.length) {
    return null;
  }

  const wrist = landmarks[0];
  const indexBase = landmarks[5];
  const middleBase = landmarks[9];
  const pinkyBase = landmarks[17];

  if (!wrist || !indexBase || !middleBase || !pinkyBase) {
    return null;
  }

  return {
    x: (wrist.x + indexBase.x + middleBase.x + pinkyBase.x) / 4,
    y: (wrist.y + indexBase.y + middleBase.y + pinkyBase.y) / 4,
  };
}

function toDisplayPoint(point) {
  if (!point) {
    return null;
  }

  return {
    x: 1 - point.x,
    y: point.y,
  };
}

function getLandmarkVisibility(landmark) {
  return landmark?.visibility ?? landmark?.presence ?? 0;
}

function buildArm(points, color, side) {
  const validPoints = points.filter(Boolean);
  if (validPoints.length !== 3) {
    return { points: validPoints, visible: false, color, side };
  }

  const visibility =
    validPoints.reduce((total, point) => total + getLandmarkVisibility(point), 0) / validPoints.length;

  return {
    points: validPoints,
    visible: visibility >= ARM_VISIBILITY_THRESHOLD,
    color,
    side,
  };
}

function getArmInfo(landmarks) {
  if (!landmarks?.length) {
    return {
      arms: [],
      detectedSides: 0,
    };
  }

  const leftArm = buildArm([landmarks[11], landmarks[13], landmarks[15]], "rgba(255, 232, 158, 0.92)", "left");
  const rightArm = buildArm([landmarks[12], landmarks[14], landmarks[16]], "rgba(154, 255, 214, 0.92)", "right");

  return {
    arms: [leftArm, rightArm],
    detectedSides: [leftArm, rightArm].filter((arm) => arm.visible).length,
  };
}

function detectSlapForHand(handKey, point, timestamp, allowImpact) {
  const entry = cameraState.handMotion.get(handKey) || {
    history: [],
    lastHitAt: 0,
  };

  entry.history.push({
    time: timestamp,
    x: point.x,
    y: point.y,
  });

  if (entry.history.length > HAND_HISTORY_LIMIT) {
    entry.history.shift();
  }

  cameraState.handMotion.set(handKey, entry);

  if (!allowImpact) {
    entry.history = entry.history.slice(-2);
    return null;
  }

  if (entry.history.length < 4 || timestamp - entry.lastHitAt < SLAP_COOLDOWN_MS) {
    return null;
  }

  const first = entry.history[0];
  const last = entry.history[entry.history.length - 1];
  const dt = last.time - first.time;
  const dy = last.y - first.y;
  const dx = Math.abs(last.x - first.x);
  const velocity = dy / Math.max(dt, 1);

  if (dt >= 45 && dt <= 260 && dy > 0.12 && velocity > 0.001 && dx < 0.22 && last.y > 0.24) {
    entry.lastHitAt = timestamp;
    entry.history = entry.history.slice(-2);

    return {
      x: last.x,
      y: last.y,
    };
  }

  return null;
}

// 捕捉格专用的宽松挥击检测：
// 不依赖严格的“向下拍”阈值，只要手在最近几帧里有足够位移（任意方向）
// 且过了冷却，就在手当前位置触发一次命中。更贴近“挥一下就算”的体感。
const CAPTURE_SWING_COOLDOWN_MS = 360;
const CAPTURE_SWING_MIN_MOVE = 0.06; // 占画面比例

function detectCaptureSwing(handKey, point, timestamp) {
  const key = `cap:${handKey}`;
  const entry = cameraState.handMotion.get(key) || { history: [], lastHitAt: 0 };

  entry.history.push({ time: timestamp, x: point.x, y: point.y });
  if (entry.history.length > HAND_HISTORY_LIMIT) {
    entry.history.shift();
  }
  cameraState.handMotion.set(key, entry);

  if (entry.history.length < 3 || timestamp - entry.lastHitAt < CAPTURE_SWING_COOLDOWN_MS) {
    return null;
  }

  // 取最近几帧里位移最大的一段，判断是否构成一次“挥动”
  let maxMove = 0;
  for (let i = 1; i < entry.history.length; i += 1) {
    const a = entry.history[i - 1];
    const b = entry.history[i];
    maxMove = Math.max(maxMove, Math.hypot(b.x - a.x, b.y - a.y));
  }

  if (maxMove >= CAPTURE_SWING_MIN_MOVE) {
    entry.lastHitAt = timestamp;
    return { x: point.x, y: point.y };
  }

  return null;
}

function completeCalibrationFromSamples() {
  const xs = cameraState.calibrationSamples.map((sample) => sample.x);
  const ys = cameraState.calibrationSamples.map((sample) => sample.y);

  if (!xs.length || !ys.length) {
    return false;
  }

  cameraState.mappingBounds = createMappingBounds(
    Math.min(...xs),
    Math.max(...xs),
    Math.min(...ys),
    Math.max(...ys),
  );
  cameraState.calibrationPhase = "ready";
  cameraState.calibrated = true;
  updateCalibrationUi();
  return true;
}

function sampleCalibration(hands, timestamp) {
  if (!hasActiveBoard()) {
    if (cameraState.calibrationPhase !== "idle") {
      resetCalibration("idle");
    }
    return;
  }

  if (cameraState.calibrationPhase === "idle") {
    resetCalibration("board");
  }

  if (cameraState.calibrationPhase === "board") {
    collectTargetZones();
    if (cameraState.boardBounds && cameraState.slotZones.length) {
      cameraState.calibrationPhase = "sweep";
      cameraState.calibrationStartedAt = timestamp;
      cameraState.calibrationSamples = [];
      updateCalibrationUi();
    }
    return;
  }

  if (cameraState.calibrationPhase !== "sweep") {
    return;
  }

  hands.forEach((hand) => {
    cameraState.calibrationSamples.push({
      x: hand.point.x,
      y: hand.point.y,
      time: timestamp,
    });
  });

  if (cameraState.calibrationSamples.length > 80) {
    cameraState.calibrationSamples.splice(0, cameraState.calibrationSamples.length - 80);
  }

  if (cameraState.calibrationSamples.length < CALIBRATION_MIN_SAMPLES) {
    return;
  }

  const xs = cameraState.calibrationSamples.map((sample) => sample.x);
  const ys = cameraState.calibrationSamples.map((sample) => sample.y);
  const spreadX = Math.max(...xs) - Math.min(...xs);
  const spreadY = Math.max(...ys) - Math.min(...ys);
  const timedOut = timestamp - cameraState.calibrationStartedAt >= CALIBRATION_TIMEOUT_MS;

  if ((spreadX >= CALIBRATION_SPREAD_X && spreadY >= CALIBRATION_SPREAD_Y) || timedOut) {
    completeCalibrationFromSamples();
  }
}

function mapCameraPointToBoard(point) {
  if (!point || !cameraState.mappingBounds || !cameraState.boardBounds) {
    return null;
  }

  const normalizedX = clamp(
    (point.x - cameraState.mappingBounds.minX) /
      Math.max(cameraState.mappingBounds.maxX - cameraState.mappingBounds.minX, 0.001),
    0,
    1,
  );
  const normalizedY = clamp(
    (point.y - cameraState.mappingBounds.minY) /
      Math.max(cameraState.mappingBounds.maxY - cameraState.mappingBounds.minY, 0.001),
    0,
    1,
  );

  return {
    x: cameraState.boardBounds.left + normalizedX * cameraState.boardBounds.width,
    y: cameraState.boardBounds.top + normalizedY * cameraState.boardBounds.height,
  };
}

function projectBoardPointToOverlay(point) {
  if (!point || !cameraState.boardBounds) {
    return null;
  }

  const mappingBounds = cameraState.mappingBounds || DEFAULT_MAPPING_BOUNDS;
  const normalizedX = clamp((point.x - cameraState.boardBounds.left) / Math.max(cameraState.boardBounds.width, 0.001), 0, 1);
  const normalizedY = clamp((point.y - cameraState.boardBounds.top) / Math.max(cameraState.boardBounds.height, 0.001), 0, 1);

  return {
    x: mappingBounds.minX + normalizedX * (mappingBounds.maxX - mappingBounds.minX),
    y: mappingBounds.minY + normalizedY * (mappingBounds.maxY - mappingBounds.minY),
  };
}

function findTargetForImpact(point) {
  if (!hasActiveBoard()) {
    return null;
  }

  if (!cameraState.targetZones.length) {
    collectTargetZones();
  }

  if (!cameraState.targetZones.length) {
    return null;
  }

  const containedZones = cameraState.targetZones.filter((zone) => {
    return point.x >= zone.left && point.x <= zone.right && point.y >= zone.top && point.y <= zone.bottom;
  });

  if (containedZones.length) {
    containedZones.sort((a, b) => {
      const distA = Math.hypot(point.x - a.centerX, point.y - a.centerY);
      const distB = Math.hypot(point.x - b.centerX, point.y - b.centerY);
      return distA - distB;
    });

    return containedZones[0].button;
  }

  let nearestZone = null;
  let nearestDistance = Number.POSITIVE_INFINITY;

  cameraState.targetZones.forEach((zone) => {
    const distance = Math.hypot(point.x - zone.centerX, point.y - zone.centerY);
    if (distance < nearestDistance) {
      nearestDistance = distance;
      nearestZone = zone;
    }
  });

  if (nearestZone && nearestDistance <= 0.26) {
    return nearestZone.button;
  }

  return null;
}

function drawOverlay(hands, armInfo) {
  if (!cameraContext || !cameraOverlay) {
    return;
  }

  const width = cameraOverlay.width;
  const height = cameraOverlay.height;

  cameraContext.clearRect(0, 0, width, height);
  cameraContext.lineCap = "round";
  cameraContext.lineJoin = "round";

  const mappingBounds = cameraState.mappingBounds || DEFAULT_MAPPING_BOUNDS;
  const guideX = mappingBounds.minX * width;
  const guideY = mappingBounds.minY * height;
  const guideWidth = (mappingBounds.maxX - mappingBounds.minX) * width;
  const guideHeight = (mappingBounds.maxY - mappingBounds.minY) * height;
  const guideStroke =
    cameraState.calibrationPhase === "ready"
      ? "rgba(146, 255, 191, 0.86)"
      : cameraState.calibrationPhase === "sweep"
        ? "rgba(255, 219, 132, 0.9)"
        : "rgba(214, 244, 224, 0.72)";

  cameraContext.save();
  cameraContext.strokeStyle = guideStroke;
  cameraContext.fillStyle = "rgba(12, 36, 25, 0.16)";
  cameraContext.lineWidth = 2;
  drawRoundedRect(cameraContext, guideX, guideY, guideWidth, guideHeight, 24);
  cameraContext.fill();
  cameraContext.stroke();

  cameraContext.strokeStyle = "rgba(245, 255, 248, 0.24)";
  cameraContext.lineWidth = 1.5;
  for (let index = 1; index < 3; index += 1) {
    const offsetX = guideX + (guideWidth / 3) * index;
    const offsetY = guideY + (guideHeight / 3) * index;
    cameraContext.beginPath();
    cameraContext.moveTo(offsetX, guideY + 8);
    cameraContext.lineTo(offsetX, guideY + guideHeight - 8);
    cameraContext.stroke();
    cameraContext.beginPath();
    cameraContext.moveTo(guideX + 8, offsetY);
    cameraContext.lineTo(guideX + guideWidth - 8, offsetY);
    cameraContext.stroke();
  }

  cameraState.slotZones.forEach((zone) => {
    const marker = projectBoardPointToOverlay({
      x: zone.centerX,
      y: zone.centerY,
    });
    if (!marker) {
      return;
    }

    cameraContext.fillStyle = "rgba(255, 255, 255, 0.12)";
    cameraContext.beginPath();
    cameraContext.arc(marker.x * width, marker.y * height, 10, 0, Math.PI * 2);
    cameraContext.fill();
  });
  cameraContext.restore();

  armInfo.arms.forEach((arm) => {
    if (!arm.visible || arm.points.length !== 3) {
      return;
    }

    cameraContext.strokeStyle = arm.color;
    cameraContext.lineWidth = 10;
    cameraContext.beginPath();
    cameraContext.moveTo(arm.points[0].x * width, arm.points[0].y * height);
    cameraContext.lineTo(arm.points[1].x * width, arm.points[1].y * height);
    cameraContext.lineTo(arm.points[2].x * width, arm.points[2].y * height);
    cameraContext.stroke();
  });

  hands.forEach((hand) => {
    const x = hand.point.x * width;
    const y = hand.point.y * height;

    cameraContext.fillStyle = hand.impact ? "rgba(255, 117, 77, 0.92)" : "rgba(255, 255, 255, 0.92)";
    cameraContext.strokeStyle = hand.impact ? "rgba(255, 245, 197, 0.96)" : "rgba(109, 185, 148, 0.96)";
    cameraContext.lineWidth = hand.impact ? 6 : 4;
    cameraContext.beginPath();
    cameraContext.arc(x, y, hand.impact ? 18 : 12, 0, Math.PI * 2);
    cameraContext.fill();
    cameraContext.stroke();

    cameraContext.fillStyle = "rgba(20, 38, 31, 0.88)";
    cameraContext.font = "700 14px Avenir Next, PingFang SC, sans-serif";
    cameraContext.textAlign = "center";
    cameraContext.fillText(hand.label, x, y - 20);

    if (hand.mappedImpact) {
      const mappedImpact = projectBoardPointToOverlay(hand.mappedImpact);
      if (mappedImpact) {
        const mappedX = mappedImpact.x * width;
        const mappedY = mappedImpact.y * height;
        cameraContext.strokeStyle = "rgba(255, 236, 183, 0.94)";
        cameraContext.lineWidth = 3;
        cameraContext.beginPath();
        cameraContext.moveTo(x, y);
        cameraContext.lineTo(mappedX, mappedY);
        cameraContext.stroke();

        cameraContext.fillStyle = "rgba(255, 139, 92, 0.95)";
        cameraContext.beginPath();
        cameraContext.arc(mappedX, mappedY, 11, 0, Math.PI * 2);
        cameraContext.fill();

        cameraContext.strokeStyle = "rgba(255, 249, 233, 0.98)";
        cameraContext.lineWidth = 3;
        cameraContext.beginPath();
        cameraContext.arc(mappedX, mappedY, 16, 0, Math.PI * 2);
        cameraContext.stroke();
      }
    }
  });

  if (!hands.some((hand) => hand.mappedImpact) && cameraState.lastMappedImpact) {
    const lastMarker = projectBoardPointToOverlay(cameraState.lastMappedImpact);
    if (lastMarker) {
      cameraContext.strokeStyle = "rgba(255, 226, 160, 0.5)";
      cameraContext.lineWidth = 2;
      cameraContext.beginPath();
      cameraContext.arc(lastMarker.x * width, lastMarker.y * height, 14, 0, Math.PI * 2);
      cameraContext.stroke();
    }
  }
}

function updateCameraFeedback(handCount, armInfo) {
  const boardActive = hasActiveBoard();
  const requireArm = cameraState.trackingMode === "arm";
  const statusText = state.paused && boardActive
    ? "游戏暂停中，预览仍在继续"
    : !boardActive
      ? handCount === 0
        ? "预览中，请把手抬到镜头前"
        : "预览中，识别状态稳定"
      : cameraState.calibrationPhase === "board"
        ? "正在锁定地洞布局"
        : cameraState.calibrationPhase === "sweep"
          ? handCount === 0
            ? "校准中，请把手放进镜头"
            : "校准中，请左右扫手并向下拍一下"
          : handCount === 0
            ? "请把手放回镜头范围"
            : requireArm && armInfo.detectedSides === 0
              ? "请把手腕和小臂一起放进镜头"
              : "识别中，向下拍击即可命中";

  setCameraLabels(statusText, `手部: ${handCount}/2`, `小臂: ${armInfo.detectedSides}/2`);
}

// ===== 关卡内 3x3 视频捕捉格 =====
// 视频画面按 3x3 划分，每一格与上方九宫格地洞一一对应。
// 当某格对应的洞里有老鼠时点亮该格；挥击落在该格即视为打中那只老鼠。
function isCaptureActive() {
  return Boolean(captureArea && !captureArea.hidden && state.mode === "camera" && isGameScreenActive());
}

function showCaptureArea() {
  if (!captureArea) {
    return;
  }
  captureArea.hidden = false;
  if (cameraState.stream && captureVideo && captureVideo.srcObject !== cameraState.stream) {
    captureVideo.srcObject = cameraState.stream;
    captureVideo.play().catch(() => {});
  }
}

function hideCaptureArea() {
  if (!captureArea) {
    return;
  }
  captureArea.hidden = true;
  captureCells.forEach((cell) => cell.classList.remove("is-target", "is-fakecat", "is-hot"));
  if (captureContext && captureOverlay) {
    captureContext.clearRect(0, 0, captureOverlay.width, captureOverlay.height);
  }
}

// 归一化落点(已镜像的显示坐标 x,y∈0-1) -> 0-8 的格子序号
function pointToCaptureCell(point) {
  if (!point) {
    return -1;
  }
  const col = clamp(Math.floor(point.x * 3), 0, 2);
  const row = clamp(Math.floor(point.y * 3), 0, 2);
  return row * 3 + col;
}

// 每帧根据当前冒出的老鼠点亮对应格子
function updateCaptureCells() {
  captureCells.forEach((cell, index) => {
    const button = targets[index];
    const entry = button ? round.active.get(button) : null;
    const hasTarget = Boolean(entry) && state.running && !state.result;
    cell.classList.toggle("is-target", hasTarget);
    cell.classList.toggle("is-fakecat", hasTarget && entry.type === "fakecat");
  });
}

function flashCaptureCell(index) {
  const cell = captureCells[index];
  if (!cell) {
    return;
  }
  cell.classList.add("is-hot");
  window.setTimeout(() => cell.classList.remove("is-hot"), 240);
}

function syncCaptureOverlaySize() {
  if (!captureOverlay) {
    return;
  }
  const width = captureOverlay.clientWidth || 0;
  const height = captureOverlay.clientHeight || 0;
  if (!width || !height) {
    return;
  }
  if (captureOverlay.width !== width || captureOverlay.height !== height) {
    captureOverlay.width = width;
    captureOverlay.height = height;
  }
}

function drawCaptureOverlay(hands) {
  if (!captureContext || !captureOverlay || captureArea?.hidden) {
    return;
  }

  syncCaptureOverlaySize();
  const width = captureOverlay.width;
  const height = captureOverlay.height;
  captureContext.clearRect(0, 0, width, height);

  hands.forEach((hand) => {
    const x = hand.point.x * width;
    const y = hand.point.y * height;
    captureContext.fillStyle = hand.impact ? "rgba(255, 117, 77, 0.95)" : "rgba(255, 255, 255, 0.9)";
    captureContext.strokeStyle = hand.impact ? "rgba(255, 245, 197, 0.96)" : "rgba(109, 185, 148, 0.96)";
    captureContext.lineWidth = hand.impact ? 5 : 3;
    captureContext.beginPath();
    captureContext.arc(x, y, hand.impact ? 16 : 11, 0, Math.PI * 2);
    captureContext.fill();
    captureContext.stroke();
  });
}

function processCameraFrame() {
  if (!cameraState.active || !cameraVideo || !cameraState.handLandmarker || !cameraState.poseLandmarker) {
    return;
  }

  cameraState.rafId = window.requestAnimationFrame(processCameraFrame);

  if (cameraVideo.readyState < 2 || cameraVideo.currentTime === cameraState.lastVideoTime) {
    return;
  }

  cameraState.lastVideoTime = cameraVideo.currentTime;
  syncOverlaySize();

  const timestamp = performance.now();
  const handResult = cameraState.handLandmarker.detectForVideo(cameraVideo, timestamp);
  const poseResult = cameraState.poseLandmarker.detectForVideo(cameraVideo, timestamp);
  const armInfo = getArmInfo(poseResult.landmarks?.[0] || []);
  const detectedHands = handResult.landmarks || [];
  const trackedHands = [];
  const handsForDrawing = [];
  const impactButtons = new Set();

  detectedHands.forEach((landmarks, index) => {
    const point = toDisplayPoint(getPalmPoint(landmarks));
    if (!point) {
      return;
    }

    const label = handResult.handedness?.[index]?.[0]?.categoryName || `手${index + 1}`;
    trackedHands.push({
      label,
      point,
    });
  });

  sampleCalibration(trackedHands, timestamp);

  const captureLive = isCaptureActive();
  const captureImpactCells = new Set();

  trackedHands.forEach((hand) => {
    // 捕捉格模式：9 格与 9 洞一一对应，无需 sweep 校准，回合进行中即可拍击命中。
    // 旧的“映射到棋盘”路径仍要求 calibrated，两者并存互不影响。
    const canImpact =
      !state.paused &&
      state.running &&
      (captureLive || cameraState.calibrated) &&
      (cameraState.trackingMode === "hand" || armInfo.detectedSides >= 1);
    const impact = detectSlapForHand(hand.label, hand.point, timestamp, canImpact);
    const mappedImpact = impact && cameraState.calibrated ? mapCameraPointToBoard(impact) : null;

    // 捕捉格用更宽松的挥动检测：只要回合进行中、手有明显移动即可命中
    const captureSwing =
      captureLive && !state.paused && state.running
        ? detectCaptureSwing(hand.label, hand.point, timestamp)
        : null;

    handsForDrawing.push({
      ...hand,
      impact: Boolean(mappedImpact) || Boolean(captureSwing),
      mappedImpact,
    });

    if (mappedImpact) {
      cameraState.lastMappedImpact = mappedImpact;
      const button = findTargetForImpact(mappedImpact);
      if (button) {
        impactButtons.add(button);
      }
    }

    // 3x3 视频捕捉格：挥动落点落在哪一格，就命中那一格对应的地洞
    if (captureSwing) {
      const cellIndex = pointToCaptureCell(captureSwing);
      if (cellIndex >= 0) {
        captureImpactCells.add(cellIndex);
      }
    }
  });

  drawOverlay(handsForDrawing, armInfo);
  updateCameraFeedback(detectedHands.length, armInfo);

  if (captureLive) {
    updateCaptureCells();
    drawCaptureOverlay(handsForDrawing);
    captureImpactCells.forEach((cellIndex) => {
      const button = targets[cellIndex];
      if (button && round.active.has(button)) {
        flashCaptureCell(cellIndex);
        impactButtons.add(button);
      }
    });
  }

  impactButtons.forEach((button) => {
    hitTarget(button);
  });
}

async function startCameraMode() {
  if (!cameraPanel || !cameraVideo) {
    return;
  }

  const sessionId = ++cameraState.sessionId;
  cameraPanel.hidden = false;
  updateCalibrationUi();
  setCameraLabels("正在加载识别模型", "手部: 未检测", "小臂: 未检测");
  setCameraTip("首次进入会加载双手和手臂识别模型，请稍等。");

  try {
    await ensureVisionTasksReady();

    if (sessionId !== cameraState.sessionId || state.mode !== "camera") {
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("当前浏览器不支持摄像头访问。");
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });

    if (sessionId !== cameraState.sessionId || state.mode !== "camera") {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }

    stopCameraTracks();
    cameraState.stream = stream;
    cameraVideo.srcObject = stream;
    await waitForVideoReady(cameraVideo);
    await cameraVideo.play();

    if (sessionId !== cameraState.sessionId || state.mode !== "camera") {
      return;
    }

    cameraState.active = true;
    cameraState.lastVideoTime = -1;
    cameraState.handMotion.clear();
    collectTargetZones();
    syncOverlaySize();
    resetCalibration(hasActiveBoard() ? "board" : "idle");
    setCameraLabels(
      hasActiveBoard() ? "正在自动校准" : "识别中，正在预览手部追踪",
      "手部: 0/2",
      "小臂: 0/2",
    );
    updateCameraTipForScreen();
    showCaptureArea();
    processCameraFrame();
  } catch (error) {
    cameraState.active = false;
    stopCameraTracks();
    clearOverlay();
    const message = describeCameraError(error);
    setCameraLabels("无法访问摄像头", "手部: 未检测", "小臂: 未检测");
    setCameraTip(message);
  }
}

function setTrackingMode(nextTrackingMode) {
  if (!nextTrackingMode) {
    return;
  }

  cameraState.trackingMode = nextTrackingMode;
  trackingButtons.forEach((button) => {
    const active = button.dataset.trackingMode === nextTrackingMode;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-selected", String(active));
  });

  cameraState.handMotion.clear();
  if (state.mode === "camera") {
    resetCalibration(hasActiveBoard() ? "board" : "idle");
  } else {
    updateCalibrationUi();
  }
}

function setMode(nextMode) {
  if (!nextMode) {
    return;
  }

  state.mode = nextMode;

  modeButtons.forEach((button) => {
    const active = button.dataset.mode === nextMode;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-selected", String(active));
  });

  if (modeText) {
    modeText.textContent = modeCopy[nextMode];
  }

  if (nextMode === "camera") {
    beginControlCalibration();

    if (!cameraState.active) {
      startCameraMode();
    } else {
      updateCalibrationUi();
    }

    updateModeDockVisibility();
    return;
  }

  stopCameraMode();
  if (cameraPanel) {
    cameraPanel.hidden = true;
  }
  updateModeDockVisibility();
}

modeButtons.forEach((button) => {
  button.addEventListener("click", () => {
    setMode(button.dataset.mode);
  });
});

trackingButtons.forEach((button) => {
  button.addEventListener("click", () => {
    setTrackingMode(button.dataset.trackingMode);
  });
});

pauseButton?.addEventListener("click", () => {
  if (!isGameScreenActive()) {
    return;
  }

  setPaused(!state.paused);
});

targets.forEach((button) => {
  button.addEventListener("click", () => {
    hitTarget(button);
  });
});

calibrationBadge?.addEventListener("click", () => {
  // 点击“开始关卡 1”正式开始关卡（计时与地鼠生成）。9 格视频直接对应 9 洞，无需 sweep 校准。
  if (state.running || state.result || !cameraState.active) {
    return;
  }

  startRound();
  // 收起摄像头控制面板，让关卡铺满；摄像头与识别循环仍在后台运行
  enterImmersive();
  updateCalibrationUi();
  updateCameraTipForScreen();
});

enterGameButton?.addEventListener("click", () => {
  setScreen("game");
});

exitGameButton?.addEventListener("click", () => {
  setScreen("home");
});

resultPrimaryButton?.addEventListener("click", () => {
  resetRound();
});

resultHomeButton?.addEventListener("click", () => {
  state.running = false;
  stopRoundTimers();
  hideResultOverlay();
  setPaused(false);
  setScreen("home");
});

window.addEventListener("resize", updateTargetZones, { passive: true });
window.addEventListener("beforeunload", stopCameraMode);

updateStats();
setScreen(homeScreen?.dataset.screen || "home");
setTrackingMode("hand");
setMode("pointer");
