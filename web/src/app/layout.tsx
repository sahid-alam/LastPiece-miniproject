import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";
import "./globals.css";
import { Header } from "@/components/Header";
import { Footer } from "@/components/Footer";
import { LiveProvider } from "@/lib/live";

export const metadata: Metadata = {
  title: "LastPiece",
  description: "A shop where every piece is the only one. Recommendations that only show what you can still buy.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full">
      <body className="flex min-h-full flex-col">
        <LiveProvider>
          {/* The header reads the URL (active tab, hide search on home), which is
              request data under cacheComponents: it needs a boundary. */}
          <Suspense
            fallback={
              <header className="border-b border-line">
                <div className="mx-auto flex h-[3.85rem] max-w-6xl items-center px-5">
                  <Link href="/" className="text-xl font-bold tracking-tight">LastPiece</Link>
                </div>
              </header>
            }
          >
            <Header />
          </Suspense>
          <main className="mx-auto w-full max-w-6xl flex-1 px-5 pb-20">{children}</main>
          <Footer />
        </LiveProvider>
      </body>
    </html>
  );
}
