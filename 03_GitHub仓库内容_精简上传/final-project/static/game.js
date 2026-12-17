(() => {
    "use strict";

    const DIGITS = "0123456789";
    const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const MODE_LABEL = { digit: "数字关", letter: "字母关", mixed: "混合关" };
    const STORAGE_KEY = "handwriting-arcade-scores-v1";
    const SOUND_KEY = "handwriting-arcade-sound";

    const board = document.getElementById("board");
    const ctx = board.getContext("2d", { willReadFrequently: true });
    const scoreEl = document.getElementById("score");
    const comboEl = document.getElementById("combo");
    const timeEl = document.getElementById("time");
    const livesEl = document.getElementById("lives");
    const promptCharEl = document.getElementById("promptChar");
    const promptSubEl = document.getElementById("promptSub");
    const modeLabelEl = document.getElementById("modeLabel");
    const roundLabelEl = document.getElementById("roundLabel");
    const highScoreEl = document.getElementById("highScore");
    const submitBtn = document.getElementById("submitBtn");
    const clearBtn = document.getElementById("clearBtn");
    const undoBtn = document.getElementById("undoBtn");
    const restartBtn = document.getElementById("restartBtn");
    const soundBtn = document.getElementById("soundBtn");
    const startOverlay = document.getElementById("startOverlay");
    const gameOverOverlay = document.getElementById("gameOverOverlay");
    const startBtn = document.getElementById("startBtn");
    const againBtn = document.getElementById("againBtn");
    const homeBtn = document.getElementById("homeBtn");
    const shareBtn = document.getElementById("shareBtn");
    const overTitle = document.getElementById("overTitle");
    const overScore = document.getElementById("overScore");
    const overCorrect = document.getElementById("overCorrect");
    const overCombo = document.getElementById("overCombo");
    const overRate = document.getElementById("overRate");
    const leaderboardList = document.getElementById("leaderboardList");
    const aiOrb = document.getElementById("aiOrb");
    const aiStatus = document.getElementById("aiStatus");
    const aiHint = document.getElementById("aiHint");
    const confidenceEl = document.getElementById("confidence");
    const confidenceFill = document.getElementById("confidenceFill");
    const top3Row = document.getElementById("top3Row");
    const aiLog = document.getElementById("aiLog");
    const toast = document.getElementById("toast");
    const confettiCanvas = document.getElementById("confetti");
    const confettiCtx = confettiCanvas.getContext("2d");

    const state = {
        mode: "digit",
        selectedMode: "digit",
        currentChar: "",
        score: 0,
        combo: 0,
        bestCombo: 0,
        lives: 3,
        time: 60,
        round: 0,
        correct: 0,
        running: false,
        locked: false,
        hasInk: false,
        soundOn: localStorage.getItem(SOUND_KEY) !== "off",
        timer: null,
        undoStack: [],
        demo: false,
        particles: [],
        confettiRaf: null,
    };

    let audioCtx = null;

    function initCanvas() {
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, board.width, board.height);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.strokeStyle = "#0b1220";
        ctx.lineWidth = 25;
    }

    function hasInkPixels() {
        const data = ctx.getImageData(0, 0, board.width, board.height).data;
        for (let i = 0; i < data.length; i += 16) {
            if (data[i] < 245 || data[i + 1] < 245 || data[i + 2] < 245) {
                return true;
            }
        }
        return false;
    }

    function clearBoard() {
        initCanvas();
        state.hasInk = false;
        state.undoStack = [];
        updateCanvasState();
    }

    function updateCanvasState() {
        submitBtn.disabled = !state.running || state.locked;
    }

    function pushUndo() {
        try {
            state.undoStack.push(ctx.getImageData(0, 0, board.width, board.height));
            if (state.undoStack.length > 20) state.undoStack.shift();
        } catch (_) {
            /* ignore */
        }
    }

    function undo() {
        if (!state.running || state.locked || state.undoStack.length === 0) return;
        const image = state.undoStack.pop();
        ctx.putImageData(image, 0, 0);
        state.hasInk = hasInkPixels();
        playTone(180, 0.06, "square", 0.03);
    }

    function pointerPos(event) {
        const rect = board.getBoundingClientRect();
        return {
            x: (event.clientX - rect.left) * (board.width / rect.width),
            y: (event.clientY - rect.top) * (board.height / rect.height),
        };
    }

    let drawing = false;
    let lastPoint = null;

    board.addEventListener("pointerdown", (event) => {
        if (!state.running || state.locked) return;
        event.preventDefault();
        board.setPointerCapture(event.pointerId);
        drawing = true;
        lastPoint = pointerPos(event);
        pushUndo();
        ctx.beginPath();
        ctx.moveTo(lastPoint.x, lastPoint.y);
        ctx.lineTo(lastPoint.x + 0.1, lastPoint.y + 0.1);
        ctx.stroke();
        state.hasInk = true;
    });

    board.addEventListener("pointermove", (event) => {
        if (!drawing || !state.running || state.locked) return;
        event.preventDefault();
        const point = pointerPos(event);
        if (!lastPoint) lastPoint = point;
        const mid = { x: (lastPoint.x + point.x) / 2, y: (lastPoint.y + point.y) / 2 };
        ctx.beginPath();
        ctx.moveTo(lastPoint.x, lastPoint.y);
        ctx.quadraticCurveTo(lastPoint.x, lastPoint.y, mid.x, mid.y);
        ctx.lineTo(point.x, point.y);
        ctx.stroke();
        lastPoint = point;
        state.hasInk = true;
    });

    function stopDrawing(event) {
        if (!drawing) return;
        drawing = false;
        lastPoint = null;
        try { board.releasePointerCapture(event.pointerId); } catch (_) { /* ignore */ }
        state.hasInk = state.hasInk || hasInkPixels();
        playTone(240, 0.03, "sine", 0.015);
    }
    board.addEventListener("pointerup", stopDrawing);
    board.addEventListener("pointercancel", stopDrawing);
    board.addEventListener("pointerleave", stopDrawing);

    function drawDemoFive() {
        initCanvas();
        ctx.lineWidth = 28;
        ctx.beginPath();
        ctx.moveTo(235, 175);
        ctx.lineTo(420, 175);
        ctx.lineTo(305, 210);
        ctx.lineTo(300, 330);
        ctx.bezierCurveTo(360, 300, 430, 330, 430, 395);
        ctx.bezierCurveTo(430, 490, 330, 530, 255, 480);
        ctx.stroke();
        state.hasInk = true;
    }

    function updateHud() {
        scoreEl.textContent = state.score;
        comboEl.textContent = `x${state.combo}`;
        timeEl.textContent = Math.max(0, state.time);
        timeEl.style.color = state.time <= 10 ? "var(--red)" : "";
        livesEl.textContent = "♥".repeat(Math.max(0, state.lives)) + "♡".repeat(Math.max(0, 3 - state.lives));
        roundLabelEl.textContent = state.round || 0;
        highScoreEl.textContent = getHighScore();
        modeLabelEl.textContent = MODE_LABEL[state.mode] || "数字关";
    }

    function randomChar() {
        const pool = state.mode === "digit" ? DIGITS : state.mode === "letter" ? LETTERS : DIGITS + LETTERS;
        let next = pool[Math.floor(Math.random() * pool.length)];
        if (pool.length > 1 && next === state.currentChar) {
            next = pool[(pool.indexOf(next) + 1 + Math.floor(Math.random() * (pool.length - 1))) % pool.length];
        }
        return next;
    }

    function modeForChar(char) {
        return DIGITS.includes(char) ? "digit" : "letter";
    }

    function resetAiPanel() {
        aiOrb.classList.remove("thinking");
        aiStatus.textContent = "等待落笔";
        aiHint.textContent = "画完点击“提交给 AI”";
        confidenceEl.textContent = "--";
        confidenceFill.style.width = "0%";
        top3Row.innerHTML = '<div class="top3-empty">等待识别结果…</div>';
    }

    function nextRound() {
        state.locked = false;
        state.currentChar = randomChar();
        state.round += 1;
        clearBoard();
        resetAiPanel();
        promptCharEl.textContent = state.currentChar;
        promptCharEl.classList.remove("pop");
        void promptCharEl.offsetWidth;
        promptCharEl.classList.add("pop");
        promptSubEl.textContent = `第 ${state.round} 题 · 写大一点、居中一点`;
        updateHud();
        updateCanvasState();
        addLog(`新题目：请写出「${state.currentChar}」`);
    }

    function startTimer() {
        clearInterval(state.timer);
        state.timer = setInterval(() => {
            if (!state.running) return;
            state.time -= 1;
            updateHud();
            if (state.time <= 0) {
                endGame("时间到！");
            }
        }, 1000);
    }

    function startGame(mode) {
        state.mode = mode;
        state.selectedMode = mode;
        state.running = true;
        state.locked = false;
        state.score = 0;
        state.combo = 0;
        state.bestCombo = 0;
        state.lives = 3;
        state.time = 60;
        state.round = 0;
        state.correct = 0;
        state.hasInk = false;
        state.undoStack = [];
        startOverlay.classList.add("hidden");
        gameOverOverlay.classList.add("hidden");
        clearBoard();
        updateHud();
        nextRound();
        startTimer();
        addLog(`模式：${MODE_LABEL[mode]}。60 秒，3 条命。`);
        playTone(520, 0.08, "triangle", 0.04);
        setTimeout(() => playTone(740, 0.1, "triangle", 0.04), 90);
    }

    function endGame(reason) {
        if (!state.running) return;
        state.running = false;
        state.locked = true;
        clearInterval(state.timer);
        updateCanvasState();
        const answered = state.round - (state.time > 0 && state.lives > 0 ? 1 : 0);
        const rate = answered > 0 ? Math.round((state.correct / answered) * 100) : 0;
        overTitle.textContent = reason || "挑战结束";
        overScore.textContent = state.score;
        overCorrect.textContent = state.correct;
        overCombo.textContent = `x${state.bestCombo}`;
        overRate.textContent = `${rate}%`;
        saveScore(state.score);
        renderLeaderboard();
        gameOverOverlay.classList.remove("hidden");
        playTone(300, 0.14, "sawtooth", 0.05);
        setTimeout(() => playTone(220, 0.2, "sawtooth", 0.04), 150);
        addLog(`游戏结束：${reason || "挑战结束"}，得分 ${state.score}。`, "bad");
    }

    function correctAnswer(points) {
        state.score += points;
        state.correct += 1;
        state.bestCombo = Math.max(state.bestCombo, state.combo);
        state.combo += 1;
        updateHud();
        promptCharEl.textContent = "✓";
        promptSubEl.textContent = `答对了！+${points} 分`;
        addLog(`✓ 正确：${state.currentChar}，+${points} 分，连击 x${state.combo}`, "good");
        burstConfetti();
        playTone(660, 0.08, "triangle", 0.06);
        setTimeout(() => playTone(880, 0.1, "triangle", 0.06), 90);
        setTimeout(() => {
            if (state.running) nextRound();
        }, 900);
    }

    function wrongAnswer() {
        state.lives -= 1;
        state.combo = 0;
        updateHud();
        promptSubEl.textContent = `AI 认为是「${lastResult || "?"}」，再试一次`;
        addLog(`✗ 错误：你写的是 ${state.currentChar}，AI 认为是 ${lastResult || "?"}`, "bad");
        playTone(220, 0.16, "sawtooth", 0.05);
        setTimeout(() => {
            if (state.lives <= 0) {
                endGame("生命值耗尽");
            } else if (state.running) {
                nextRound();
            }
        }, 1200);
    }

    let lastResult = "";

    async function submitDrawing() {
        if (!state.running || state.locked) return;
        if (!state.hasInk && !hasInkPixels()) {
            showToast("画板还是空的，先写一个字符");
            return;
        }
        state.locked = true;
        updateCanvasState();
        aiOrb.classList.add("thinking");
        aiStatus.textContent = "AI 识别中…";
        aiHint.textContent = "正在分析笔迹";
        submitBtn.disabled = true;

        try {
            const blob = await new Promise((resolve) => board.toBlob(resolve, "image/png"));
            if (!blob) throw new Error("画板导出失败");
            const form = new FormData();
            form.append("file", blob, "drawing.png");
            form.append("mode", modeForChar(state.currentChar));
            const response = await fetch("/api/predict", { method: "POST", body: form });
            const data = await response.json();
            if (!response.ok || !data.ok) throw new Error(data.error || "识别失败");

            lastResult = data.result;
            renderAiResult(data);
            showToast(`AI：${data.result}（${data.confidence}%）`);

            if (data.result === state.currentChar) {
                const points = 10 + state.combo * 2;
                correctAnswer(points);
            } else {
                wrongAnswer();
            }
        } catch (error) {
            state.locked = false;
            updateCanvasState();
            aiOrb.classList.remove("thinking");
            aiStatus.textContent = "识别失败";
            aiHint.textContent = "请再试一次";
            addLog(`识别失败：${error.message}`, "bad");
            showToast(error.message || "识别失败，请重试");
        }
    }

    function renderAiResult(data) {
        aiOrb.classList.remove("thinking");
        aiStatus.textContent = `我觉得是「${data.result}」`;
        aiHint.textContent = data.confidence < 30 ? "置信度偏低，笔画可以再清楚一点" : "这是 AI 的当前判断";
        confidenceEl.textContent = `${data.confidence}%`;
        confidenceFill.style.width = `${Math.min(100, data.confidence)}%`;
        top3Row.innerHTML = "";
        (data.top3 || []).forEach((item, index) => {
            const row = document.createElement("div");
            row.className = "top3-item";
            const char = document.createElement("strong");
            char.textContent = item.char;
            const bar = document.createElement("div");
            bar.className = "top3-bar";
            const fill = document.createElement("i");
            fill.style.width = `${Math.min(100, item.confidence)}%`;
            bar.appendChild(fill);
            const value = document.createElement("small");
            value.textContent = `${item.confidence}%`;
            row.append(char, bar, value);
            top3Row.appendChild(row);
        });
    }

    function getScores() {
        try {
            const raw = localStorage.getItem(STORAGE_KEY);
            const data = raw ? JSON.parse(raw) : [];
            return Array.isArray(data) ? data : [];
        } catch (_) {
            return [];
        }
    }

    function getHighScore() {
        const scores = getScores();
        return scores.length ? Math.max(...scores.map((item) => Number(item.score) || 0)) : 0;
    }

    function saveScore(score) {
        if (!score || score <= 0) return;
        const scores = getScores();
        scores.push({ score, mode: state.mode, date: new Date().toLocaleDateString("zh-CN") });
        scores.sort((a, b) => b.score - a.score);
        localStorage.setItem(STORAGE_KEY, JSON.stringify(scores.slice(0, 8)));
    }

    function renderLeaderboard() {
        if (!leaderboardList) return;
        const scores = getScores().slice(0, 5);
        leaderboardList.innerHTML = "";
        if (!scores.length) {
            leaderboardList.innerHTML = '<div class="leaderboard-empty">还没有记录，来当第一名。</div>';
            return;
        }
        scores.forEach((item, index) => {
            const row = document.createElement("div");
            row.className = "leaderboard-row";
            const left = document.createElement("span");
            left.textContent = `${index + 1}. ${MODE_LABEL[item.mode] || "挑战"} · ${item.date || ""}`;
            const right = document.createElement("strong");
            right.textContent = item.score;
            row.append(left, right);
            leaderboardList.appendChild(row);
        });
    }

    function addLog(text, type = "") {
        const p = document.createElement("p");
        if (type) p.className = type;
        p.textContent = text;
        aiLog.appendChild(p);
        while (aiLog.children.length > 5) aiLog.removeChild(aiLog.firstChild);
        aiLog.scrollTop = aiLog.scrollHeight;
    }

    function showToast(text) {
        toast.textContent = text;
        toast.classList.add("show");
        clearTimeout(showToast._timer);
        showToast._timer = setTimeout(() => toast.classList.remove("show"), 2200);
    }

    function ensureAudio() {
        if (!audioCtx) {
            const AudioCtor = window.AudioContext || window.webkitAudioContext;
            if (AudioCtor) audioCtx = new AudioCtor();
        }
        if (audioCtx && audioCtx.state === "suspended") audioCtx.resume();
        return audioCtx;
    }

    function playTone(freq, duration, type = "sine", volume = 0.04) {
        if (!state.soundOn) return;
        const audio = ensureAudio();
        if (!audio) return;
        const osc = audio.createOscillator();
        const gain = audio.createGain();
        osc.type = type;
        osc.frequency.value = freq;
        gain.gain.setValueAtTime(volume, audio.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.0001, audio.currentTime + duration);
        osc.connect(gain).connect(audio.destination);
        osc.start();
        osc.stop(audio.currentTime + duration);
    }

    function resizeConfetti() {
        confettiCanvas.width = window.innerWidth;
        confettiCanvas.height = window.innerHeight;
    }

    function burstConfetti() {
        resizeConfetti();
        confettiCanvas.style.display = "block";
        const colors = ["#22d3ee", "#a78bfa", "#f472b6", "#fbbf24", "#34d399"];
        for (let i = 0; i < 90; i++) {
            state.particles.push({
                x: window.innerWidth / 2 + (Math.random() - 0.5) * 160,
                y: window.innerHeight * 0.42,
                vx: (Math.random() - 0.5) * 12,
                vy: -Math.random() * 11 - 2,
                g: 0.28 + Math.random() * 0.18,
                size: 3 + Math.random() * 5,
                color: colors[Math.floor(Math.random() * colors.length)],
                life: 1,
                rot: Math.random() * Math.PI,
                vr: (Math.random() - 0.5) * 0.2,
            });
        }
        if (!state.confettiRaf) animateConfetti();
    }

    function animateConfetti() {
        confettiCtx.clearRect(0, 0, confettiCanvas.width, confettiCanvas.height);
        state.particles = state.particles.filter((p) => p.life > 0 && p.y < window.innerHeight + 40);
        for (const p of state.particles) {
            p.x += p.vx;
            p.y += p.vy;
            p.vy += p.g;
            p.rot += p.vr;
            p.life -= 0.008;
            confettiCtx.save();
            confettiCtx.translate(p.x, p.y);
            confettiCtx.rotate(p.rot);
            confettiCtx.globalAlpha = Math.max(0, p.life);
            confettiCtx.fillStyle = p.color;
            confettiCtx.fillRect(-p.size / 2, -p.size / 2, p.size, p.size * 0.6);
            confettiCtx.restore();
        }
        if (state.particles.length) {
            state.confettiRaf = requestAnimationFrame(animateConfetti);
        } else {
            state.confettiRaf = null;
            confettiCanvas.style.display = "none";
        }
    }

    function showStart() {
        state.running = false;
        clearInterval(state.timer);
        gameOverOverlay.classList.add("hidden");
        startOverlay.classList.remove("hidden");
        renderLeaderboard();
        highScoreEl.textContent = getHighScore();
        updateCanvasState();
    }

    function setSelectedMode(mode) {
        state.selectedMode = mode;
        document.querySelectorAll(".mode-card").forEach((card) => {
            card.classList.toggle("active", card.dataset.mode === mode);
        });
    }

    document.querySelectorAll(".mode-card").forEach((card) => {
        card.addEventListener("click", () => setSelectedMode(card.dataset.mode));
    });

    startBtn.addEventListener("click", () => startGame(state.selectedMode));
    againBtn.addEventListener("click", () => startGame(state.mode));
    homeBtn.addEventListener("click", showStart);
    restartBtn.addEventListener("click", () => {
        if (state.running) startGame(state.mode);
        else showStart();
    });
    submitBtn.addEventListener("click", submitDrawing);
    clearBtn.addEventListener("click", () => {
        if (!state.locked) clearBoard();
    });
    undoBtn.addEventListener("click", undo);
    soundBtn.addEventListener("click", () => {
        state.soundOn = !state.soundOn;
        localStorage.setItem(SOUND_KEY, state.soundOn ? "on" : "off");
        soundBtn.textContent = state.soundOn ? "🔊" : "🔇";
        if (state.soundOn) playTone(600, 0.06, "sine", 0.03);
    });
    shareBtn.addEventListener("click", async () => {
        const text = `我在 AI 手写街机拿了 ${state.score} 分，最高连击 x${state.bestCombo}！来挑战我：${location.origin}`;
        try {
            await navigator.clipboard.writeText(text);
            showToast("成绩已复制，去分享吧");
        } catch (_) {
            showToast(text);
        }
    });

    document.addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
            if (!startOverlay.classList.contains("hidden")) {
                startGame(state.selectedMode);
            } else if (!gameOverOverlay.classList.contains("hidden")) {
                startGame(state.mode);
            } else {
                submitDrawing();
            }
        } else if (event.key.toLowerCase() === "c" && state.running && !state.locked) {
            clearBoard();
        } else if (event.key.toLowerCase() === "z" && state.running && !state.locked) {
            undo();
        }
    });

    function setupDemo() {
        const params = new URLSearchParams(location.search);
        if (params.get("demo") !== "1") return;
        state.demo = true;
        state.mode = "mixed";
        state.currentChar = "5";
        state.score = 1280;
        state.combo = 7;
        state.bestCombo = 7;
        state.lives = 2;
        state.time = 42;
        state.round = 12;
        state.correct = 10;
        state.running = true;
        startOverlay.classList.add("hidden");
        gameOverOverlay.classList.add("hidden");
        drawDemoFive();
        updateHud();
        highScoreEl.textContent = "2160";
        promptCharEl.textContent = "5";
        promptSubEl.textContent = "第 12 题 · 写大一点、居中一点";
        aiOrb.classList.remove("thinking");
        aiStatus.textContent = "我觉得是「5」";
        aiHint.textContent = "这是 AI 的当前判断";
        confidenceEl.textContent = "91.2%";
        confidenceFill.style.width = "91.2%";
        top3Row.innerHTML = "";
        [["5", 91.2], ["6", 5.6], ["S", 1.8]].forEach(([char, value], index) => {
            const row = document.createElement("div");
            row.className = "top3-item";
            const c = document.createElement("strong");
            c.textContent = char;
            const bar = document.createElement("div");
            bar.className = "top3-bar";
            const fill = document.createElement("i");
            fill.style.width = `${value}%`;
            bar.appendChild(fill);
            const v = document.createElement("small");
            v.textContent = `${value}%`;
            row.append(c, bar, v);
            top3Row.appendChild(row);
        });
        aiLog.innerHTML = "";
        addLog("模式：混合关。60 秒，3 条命。");
        addLog("✓ 正确：A，+22 分，连击 x7", "good");
        addLog("新题目：请写出「5」");
        updateCanvasState();
    }

    initCanvas();
    soundBtn.textContent = state.soundOn ? "🔊" : "🔇";
    setSelectedMode("digit");
    renderLeaderboard();
    highScoreEl.textContent = getHighScore();
    setupDemo();
    updateCanvasState();
})();
