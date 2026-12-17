
// =====================================
// OBJECTVISION - FRONTEND CONTROLLER
// =====================================

// DOM ELEMENTS
const modeButtons = document.querySelectorAll(".mode-btn");

const previewPanel = document.querySelector(".preview-panel");
const previewContent = document.getElementById("preview-content");
const previewTitle = document.getElementById("preview-title");
const previewDescription = document.getElementById("preview-description");
const previewStatus = document.getElementById("preview-status");

const imagePreview = document.getElementById("image-preview");
const videoPreview = document.getElementById("video-preview");
const cameraFeed = document.getElementById("camera-feed");
const detectionCanvas = document.getElementById("detection-canvas");

const imageInput = document.getElementById("image-input");
const videoInput = document.getElementById("video-input");

const startCameraButton = document.getElementById("start-camera");
const stopCameraButton = document.getElementById("stop-camera");
const cameraControls = document.getElementById("camera-controls");

const detectionStatus = document.getElementById("detection-status");
const resultsEmpty = document.getElementById("results-empty");
const resultsList = document.getElementById("results-list");

const objectCount = document.getElementById("object-count");
const confidenceValue = document.getElementById("confidence-value");
const fpsValue = document.getElementById("fps-value");


// APPLICATION STATE
let currentMode = "live";
let currentImageURL = null;
let currentVideoURL = null;
let statsTimer = null;
let cameraRunning = false;


// =====================================
// RESULTS
// =====================================

function resetResults() {
    detectionStatus.textContent = "● Ready";
    objectCount.textContent = "0";
    confidenceValue.textContent = "-";
    fpsValue.textContent = "-";

    resultsEmpty.hidden = false;
    resultsList.hidden = true;
    resultsList.innerHTML = "";
}


function displayResults(data) {
    const detections = data.detections || [];

    objectCount.textContent = data.count ?? detections.length;

    if (detections.length > 0) {
        const validConfidences = detections
            .filter(item => typeof item.confidence === "number")
            .map(item => item.confidence);

        if (validConfidences.length > 0) {
            const average = validConfidences.reduce(
                (sum, value) => sum + value, 0
            ) / validConfidences.length;

            confidenceValue.textContent =
                (average * 100).toFixed(1) + "%";
        } else {
            confidenceValue.textContent = "-";
        }
    } else {
        confidenceValue.textContent = "-";
    }

    resultsEmpty.hidden = detections.length > 0;
    resultsList.hidden = detections.length === 0;
    resultsList.innerHTML = "";

    detections.forEach(item => {
        const resultItem = document.createElement("div");
        resultItem.className = "detection-item";

        const label = document.createElement("strong");
        label.textContent = item.label;

        const confidence = document.createElement("span");

        confidence.textContent =
            typeof item.confidence === "number"
                ? (item.confidence * 100).toFixed(1) + "%"
                : "Detected";

        resultItem.appendChild(label);
        resultItem.appendChild(confidence);
        resultsList.appendChild(resultItem);
    });
}


// =====================================
// PREVIEW RESET
// =====================================

function resetPreview() {
    previewContent.hidden = false;

    cameraFeed.hidden = true;
    imagePreview.hidden = true;
    videoPreview.hidden = true;
    detectionCanvas.hidden = true;

    cameraControls.hidden = true;

    imagePreview.removeAttribute("src");

    videoPreview.pause();
    videoPreview.removeAttribute("src");
    videoPreview.load();

    if (currentImageURL) {
        URL.revokeObjectURL(currentImageURL);
        currentImageURL = null;
    }

    if (currentVideoURL) {
        URL.revokeObjectURL(currentVideoURL);
        currentVideoURL = null;
    }

    previewPanel.classList.remove("active-preview");

    resetResults();
}


// =====================================
// MODE SWITCHING
// =====================================

function updateMode(mode) {
    if (cameraRunning) {
        stopCamera();
    }

    currentMode = mode;

    modeButtons.forEach(button => {
        button.classList.toggle(
            "active",
            button.dataset.mode === mode
        );
    });

    resetPreview();

    if (mode === "live") {
        previewStatus.textContent = "Camera Ready";
        previewTitle.textContent = "Camera Ready!";
        previewDescription.textContent =
            "Start your webcam to begin real-time detection.";

        startCameraButton.hidden = false;
    }

    else if (mode === "image") {
        previewStatus.textContent = "Image Mode";
        previewTitle.textContent = "Upload an Image";
        previewDescription.textContent =
            "Choose an image to detect objects.";

        startCameraButton.hidden = true;
    }

    else if (mode === "video") {
        previewStatus.textContent = "Video Mode";
        previewTitle.textContent = "Upload a Video";
        previewDescription.textContent =
            "Choose a video to process and detect objects.";

        startCameraButton.hidden = true;
    }
}


modeButtons.forEach(button => {
    button.addEventListener("click", () => {
        updateMode(button.dataset.mode);
    });
});


// =====================================
// IMAGE BOUNDING BOXES
// =====================================

function drawBoundingBoxes(detections) {
    const image = imagePreview;
    const canvas = detectionCanvas;
    const ctx = canvas.getContext("2d");

    if (!image.complete || !image.naturalWidth) return;

    const panelWidth = previewPanel.clientWidth;
    const panelHeight = previewPanel.clientHeight;

    canvas.width = panelWidth;
    canvas.height = panelHeight;

    const scale = Math.min(
        panelWidth / image.naturalWidth,
        panelHeight / image.naturalHeight
    );

    const offsetX =
        (panelWidth - image.naturalWidth * scale) / 2;

    const offsetY =
        (panelHeight - image.naturalHeight * scale) / 2;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    detections.forEach(item => {
        const [x1, y1, x2, y2] = item.box;

        const x = offsetX + x1 * scale;
        const y = offsetY + y1 * scale;

        const width = (x2 - x1) * scale;
        const height = (y2 - y1) * scale;

        ctx.strokeStyle = "#16A36A";
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, width, height);

        const label =
            `${item.label} ${(item.confidence * 100).toFixed(1)}%`;

        ctx.font = "bold 16px Arial";

        const textWidth = ctx.measureText(label).width;

        ctx.fillStyle = "#16A36A";
        ctx.fillRect(x, Math.max(0, y - 25), textWidth + 12, 25);

        ctx.fillStyle = "#FFFFFF";
        ctx.fillText(label, x + 6, Math.max(16, y - 7));
    });

    canvas.hidden = false;
}


// =====================================
// IMAGE UPLOAD + DETECTION
// =====================================

imageInput.addEventListener("change", async () => {
    const file = imageInput.files[0];

    if (!file) return;

    if (currentMode !== "image") {
        updateMode("image");
    }

    previewContent.hidden = true;

    currentImageURL = URL.createObjectURL(file);

    imagePreview.src = currentImageURL;
    imagePreview.hidden = false;

    previewPanel.classList.add("active-preview");

    previewStatus.textContent = "Processing Image...";
    detectionStatus.textContent = "● Processing...";

    try {
        await imagePreview.decode();

        const formData = new FormData();
        formData.append("image", file);

        const response = await fetch("/detect", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Image detection failed");
        }

        displayResults(data);
        drawBoundingBoxes(data.detections);

        detectionStatus.textContent = "● Detection Complete";
        previewStatus.textContent = "Detection Complete";

    } catch (error) {
        console.error(error);

        detectionStatus.textContent = "● Detection Failed";
        previewStatus.textContent = "Detection Failed";

        alert(error.message);
    }
});


// =====================================
// VIDEO UPLOAD + DETECTION
// =====================================

videoInput.addEventListener("change", async () => {
    const file = videoInput.files[0];

    if (!file) return;

    if (currentMode !== "video") {
        updateMode("video");
    }

    previewContent.hidden = true;

    currentVideoURL = URL.createObjectURL(file);

    // Show original video while processing
    videoPreview.src = currentVideoURL;
    videoPreview.hidden = false;

    previewPanel.classList.add("active-preview");

    previewStatus.textContent = "Processing Video...";
    detectionStatus.textContent = "● Processing Video";

    objectCount.textContent = "Processing...";
    confidenceValue.textContent = "-";
    fpsValue.textContent = "-";

    resultsEmpty.hidden = false;
    resultsEmpty.querySelector("h3").textContent =
        "Video processing in progress";

    resultsEmpty.querySelector("p").textContent =
        "YOLO is analyzing the video frame by frame. Please wait.";

    resultsList.hidden = true;

    try {
        const formData = new FormData();
        formData.append("video", file);

        const response = await fetch("/detect-video", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Video detection failed");
        }

        // Display processed video
        videoPreview.src = data.output;
        videoPreview.controls = true;
        videoPreview.load();

        await videoPreview.play().catch(() => {});

        // Show video detection statistics
        const objectResults = Object.entries(data.objects || {})
            .map(([label, count]) => ({
                label: `${label} (${count} frame detections)`,
                confidence: null
            }));

        displayResults({
            count: data.total_detections,
            detections: objectResults
        });

        fpsValue.textContent = data.processing_fps + " FPS";

        detectionStatus.textContent = "● Video Detection Complete";
        previewStatus.textContent = "Processed Video";

        resultsEmpty.querySelector("h3").textContent =
            "No objects detected";

        resultsEmpty.querySelector("p").textContent =
            "No supported objects were found in this video.";

    } catch (error) {
        console.error(error);

        detectionStatus.textContent = "● Video Detection Failed";
        previewStatus.textContent = "Processing Failed";

        alert(error.message);
    }
});


// =====================================
// WEBCAM STATISTICS
// =====================================

async function updateCameraStats() {
    if (!cameraRunning) return;

    try {
        const response = await fetch("/camera-stats");

        if (!response.ok) return;

        const data = await response.json();

        if (!cameraRunning) return;

        displayResults(data);

        fpsValue.textContent = data.fps + " FPS";

        detectionStatus.textContent = "● Live Detection";

    } catch (error) {
        console.error("Statistics error:", error);
    }
}


// =====================================
// START WEBCAM
// =====================================

async function startCamera() {
    try {
        startCameraButton.disabled = true;

        previewStatus.textContent = "Starting Camera...";

        const response = await fetch("/start-camera", {
            method: "POST"
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Cannot start webcam");
        }

        cameraRunning = true;

        previewContent.hidden = true;

        cameraFeed.hidden = true;

        // MJPEG stream is displayed through the image element
        imagePreview.src = "/video-feed?t=" + Date.now();
        imagePreview.hidden = false;

        previewPanel.classList.add("active-preview");

        cameraControls.hidden = false;

        previewStatus.textContent = "Live Detection Active";
        detectionStatus.textContent = "● Live Detection";

        // Update statistics periodically
        statsTimer = setInterval(updateCameraStats, 700);

    } catch (error) {
        console.error("Camera error:", error);

        previewStatus.textContent = "Camera Error";

        alert(error.message);

        await stopCamera();

    } finally {
        startCameraButton.disabled = false;
    }
}


// =====================================
// STOP WEBCAM
// =====================================

async function stopCamera() {
    cameraRunning = false;

    if (statsTimer) {
        clearInterval(statsTimer);
        statsTimer = null;
    }

    imagePreview.removeAttribute("src");
    imagePreview.hidden = true;

    cameraFeed.hidden = true;
    cameraControls.hidden = true;

    try {
        await fetch("/stop-camera", {
            method: "POST"
        });
    } catch (error) {
        console.error("Camera stop error:", error);
    }

    if (currentMode === "live") {
        previewContent.hidden = false;
        previewPanel.classList.remove("active-preview");

        previewStatus.textContent = "Camera Ready";
        detectionStatus.textContent = "● Ready";
    }
}


// =====================================
// BUTTON EVENTS
// =====================================

startCameraButton.addEventListener("click", startCamera);
stopCameraButton.addEventListener("click", stopCamera);


// INITIALIZE
resetResults();
