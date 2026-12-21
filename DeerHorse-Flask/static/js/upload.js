const dropArea = document.getElementById("drop-area");
const imageInput = document.getElementById("image-input");

const previewContainer = document.getElementById("preview-container");
const previewImage = document.getElementById("preview-image");
const fileName = document.getElementById("file-name");
const resetButton = document.getElementById("reset-button");

function displayPreview(file) {
  if (!file) return;

  const allowedTypes = ["image/jpeg", "image/png"];

  if (!allowedTypes.includes(file.type)) {
    alert("Gunakan gambar JPG, JPEG, atau PNG.");
    imageInput.value = "";
    return;
  }

  if (file.size > 5 * 1024 * 1024) {
    alert("Ukuran gambar maksimal 5 MB.");
    imageInput.value = "";
    return;
  }

  const reader = new FileReader();

  reader.onload = function (event) {
    previewImage.src = event.target.result;
    previewContainer.style.display = "block";
    fileName.textContent = file.name;
  };

  reader.readAsDataURL(file);
}

// Pilih gambar
imageInput.addEventListener("change", function () {
  displayPreview(this.files[0]);
});

// Drag over
dropArea.addEventListener("dragover", function (event) {
  event.preventDefault();
  dropArea.classList.add("drag-active");
});

// Drag leave
dropArea.addEventListener("dragleave", function () {
  dropArea.classList.remove("drag-active");
});

// Drop image
dropArea.addEventListener("drop", function (event) {
  event.preventDefault();
  dropArea.classList.remove("drag-active");

  const file = event.dataTransfer.files[0];

  if (!file) return;

  const transfer = new DataTransfer();
  transfer.items.add(file);

  imageInput.files = transfer.files;

  displayPreview(file);
});

// Reset image
resetButton.addEventListener("click", function () {
  imageInput.value = "";
  previewImage.src = "";
  fileName.textContent = "";
  previewContainer.style.display = "none";
});
