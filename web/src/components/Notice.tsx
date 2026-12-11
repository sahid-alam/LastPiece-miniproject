export function Notice({
  tone = "info",
  children,
}: {
  tone?: "info" | "error" | "sold";
  children: React.ReactNode;
}) {
  const styles = {
    info: "border-line bg-card text-ink",
    error: "border-stamp/40 bg-stamp/5 text-ink",
    sold: "border-stamp/40 bg-stamp/5 text-ink",
  }[tone];
  return (
    <div role={tone === "info" ? "status" : "alert"} className={`rounded-xl border px-5 py-4 ${styles}`}>
      {children}
    </div>
  );
}
