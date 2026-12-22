import type { MouseEvent } from "react";

/**
 * Pointer-bounds light-dismiss fallback for native <dialog closedby="any">
 * (for browsers such as Safari that do not yet implement closedby).
 * Attach to onClick on the <dialog> element.
 */
export function handleDialogBackdropClick(
  e: MouseEvent<HTMLDialogElement>,
  onClose?: () => void,
): void {
  const dialog = e.currentTarget;
  if (!dialog.open) return;
  if ("closedBy" in HTMLDialogElement.prototype && dialog.getAttribute("closedby") === "any") {
    return;
  }
  const r = dialog.getBoundingClientRect();
  const isOutside =
    e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  if (isOutside) {
    dialog.close("");
    onClose?.();
  }
}
