/**
 * Native <dialog> confirmation helper strictly following Modern Web Guidance.
 */

export function confirmAction({
  title = "Подтверждение",
  message = "",
  confirmLabel = "Подтвердить",
  cancelLabel = "Отмена",
  destructive = false,
}) {
  const dialog = document.getElementById("confirm-dialog");
  const titleEl = document.getElementById("confirm-dialog-title");
  const msgEl = document.getElementById("confirm-dialog-message");
  const okBtn = document.getElementById("confirm-dialog-ok");
  const cancelBtn = dialog.querySelector('button[value="cancel"]');

  titleEl.textContent = title;
  msgEl.textContent = message;
  okBtn.textContent = confirmLabel;
  okBtn.classList.toggle("btn-danger", Boolean(destructive));
  okBtn.classList.toggle("btn-primary", !destructive);
  if (cancelBtn) {
    cancelBtn.textContent = cancelLabel;
  }

  return new Promise((resolve) => {
    const onClose = () => {
      const choice = dialog.returnValue;
      dialog.returnValue = "";
      resolve(choice === "confirm");
    };
    dialog.addEventListener("close", onClose, { once: true });
    dialog.showModal();
  });
}
