// Hands a photo from the search bar to the results page during client-side
// navigation. Kept in memory only: uploads never touch storage on this side.

let pending: { file: File; url: string } | null = null;

export function setSearchPhoto(file: File): void {
  if (pending) URL.revokeObjectURL(pending.url);
  pending = { file, url: URL.createObjectURL(file) };
}

export function getSearchPhoto(): { file: File; url: string } | null {
  return pending;
}
