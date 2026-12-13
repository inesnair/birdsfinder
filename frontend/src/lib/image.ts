// Outils image côté navigateur.

export async function loadImage(file: Blob): Promise<HTMLImageElement> {
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.decoding = "async";
    img.src = url;
    await img.decode();
    return img;
  } catch {
    URL.revokeObjectURL(url);
    throw new Error("Cette image ne peut pas être lue. Essaie une photo JPEG ou PNG.");
  }
}

/**
 * Copie de la photo sans aucune métadonnée (ni GPS, ni appareil, ni date) :
 * l'image est redessinée puis réencodée en JPEG, au plus `maxSide` pixels.
 * Utilisée avant d'envoyer une photo de correction.
 */
export async function stripAndResize(img: HTMLImageElement, maxSide = 1024): Promise<Blob> {
  const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Le navigateur ne permet pas de préparer la photo.");
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("Préparation de la photo impossible."))), "image/jpeg", 0.88),
  );
}
