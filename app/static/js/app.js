// ── Config ────────────────────────────────────────────────
const API_URL = "http://localhost:8001/detect";

// ── Element References ────────────────────────────────────
const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const browseBtn = document.getElementById("browseBtn");
const detectBtn = document.getElementById("detectBtn");
const confidenceSlider = document.getElementById("confidenceSlider");
const confidenceValue = document.getElementById("confidenceValue");
const resultsSection = document.getElementById("resultsSection");
const loadingOverlay = document.getElementById("loadingOverlay");
const originalImage = document.getElementById("originalImage");
const annotatedImage = document.getElementById("annotatedImage");
const totalDefects = document.getElementById("totalDefects");
const inferenceTime = document.getElementById("inferenceTime");
const defectCards = document.getElementById("defectCards");
const noDefects = document.getElementById("noDefects");

// ── State ─────────────────────────────────────────────────
let selectedFile = null;

// ── Confidence Slider ─────────────────────────────────────
confidenceSlider.addEventListener("input", () => {
    confidenceValue.textContent = parseFloat(confidenceSlider.value).toFixed(2);
});

// ── File Selection via Browse Button ─────────────────────
browseBtn.addEventListener("click", () => fileInput.click());

fileInput.addEventListener("change", (e) => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
});

// ── Drag and Drop ─────────────────────────────────────────
dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) handleFile(file);
});

dropZone.addEventListener("click", (e) => {
    if (e.target !== browseBtn) fileInput.click();
});

// ── Handle File Selection ─────────────────────────────────
function handleFile(file) {
    selectedFile = file;

    // Show preview in drop zone
    const reader = new FileReader();
    reader.onload = (e) => {
        dropZone.innerHTML = `
            <div class="drop-zone-content">
                <img src="${e.target.result}" 
                     style="max-height:200px; max-width:100%; border-radius:8px; object-fit:contain;">
                <p style="margin-top:0.5rem; color:var(--accent)">${file.name}</p>
                <span style="color:var(--text-secondary)">Click to change image</span>
            </div>
        `;
        dropZone.onclick = () => fileInput.click();
    };
    reader.readAsDataURL(file);

    // Enable detect button
    detectBtn.disabled = false;
}

// ── Run Detection ─────────────────────────────────────────
detectBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    // Show loading overlay
    loadingOverlay.style.display = "flex";
    detectBtn.disabled = true;

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 120000);

    try {
        // Build form data
        const formData = new FormData();
        formData.append("file", selectedFile);

        const confidence = parseFloat(confidenceSlider.value);
        const url = `${API_URL}?confidence=${confidence}`;

        // Send to API
        const response = await fetch(url, {
            method: "POST",
            body: formData,
            signal: controller.signal
        });

        const data = await response.json();

        if (!data.success) {
            alert("Detection failed: " + data.error);
            return;
        }

        // Show original image
        const reader = new FileReader();
        reader.onload = (e) => {
            originalImage.src = e.target.result;
        };
        reader.readAsDataURL(selectedFile);

        // Show annotated image from base64
        annotatedImage.src = "data:image/jpeg;base64," + data.annotated_image;

        // Update stats
        totalDefects.textContent = data.total_defects;
        inferenceTime.textContent = data.inference_ms + "ms";

        // Build defect cards
        defectCards.innerHTML = "";
        if (data.detections.length === 0) {
            noDefects.hidden = false;
            defectCards.hidden = true;
        } else {
            noDefects.hidden = true;
            defectCards.hidden = false;
            data.detections.forEach(defect => {
                const conf = defect.avg_confidence;
                const severity = conf >= 0.8 ? "high" : conf >= 0.6 ? "medium" : "low";
                const card = document.createElement("div");
                card.className = `defect-card ${severity}`;
                card.innerHTML = `
                    <div class="defect-card-name">${defect.class.replace(/_/g, " ")}</div>
                    <div class="defect-card-count">${defect.count}x</div>
                    <div class="defect-card-conf">Avg confidence: ${(conf * 100).toFixed(1)}%</div>
                    <div class="conf-bar">
                        <div class="conf-bar-fill" style="width:${conf * 100}%"></div>
                    </div>
                `;
                defectCards.appendChild(card);
            });
        }

        // Show results section
        resultsSection.hidden = false;
        resultsSection.scrollIntoView({ behavior: "smooth" });

    } catch (error) {
        if (error.name === "AbortError") {
            alert("Request timed out after 120 seconds. Make sure the server is running on port 8001.");
        } else {
            alert("Could not connect to the API. Make sure the server is running on port 8001.");
        }
        console.error(error);
    } finally {
        clearTimeout(timeout);
        loadingOverlay.style.display = "none";
        detectBtn.disabled = false;
    }
});