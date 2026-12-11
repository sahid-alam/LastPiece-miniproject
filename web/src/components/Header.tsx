"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Suspense } from "react";
import { useLive } from "@/lib/live";
import { SearchBar } from "./SearchBar";

const NAV = [
  { href: "/", label: "Shop" },
  { href: "/sell", label: "Sell a piece" },
  { href: "/insights", label: "Insights" },
  { href: "/how-it-works", label: "How it works" },
];

export function Header() {
  const { stats, offline } = useLive();
  const path = usePathname();
  const home = path === "/";

  return (
    <header className="border-b border-line bg-paper/95 backdrop-blur supports-[backdrop-filter]:bg-paper/80 sticky top-0 z-20">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-3 px-5 py-3">
        <Link href="/" className="text-xl font-bold tracking-tight">
          LastPiece
        </Link>
        <nav className="flex gap-1 text-sm">
          {NAV.map((n) => (
            <Link
              key={n.href}
              href={n.href}
              className={`rounded-full px-3 py-1.5 ${path === n.href ? "bg-ink text-paper" : "text-mute hover:text-ink"}`}
            >
              {n.label}
            </Link>
          ))}
        </nav>
        {!home && (
          <div className="order-last w-full md:order-none md:flex-1">
            <Suspense fallback={<div className="h-11" />}>
              <SearchBar />
            </Suspense>
          </div>
        )}
        <p className="ml-auto text-sm text-mute" aria-live="polite">
          {offline ? (
            <span className="text-stamp">Shop server offline</span>
          ) : stats ? (
            <>
              <span className="font-semibold text-ink tabular-nums">{stats.n_available.toLocaleString()}</span>
              {` pieces for sale${stats.n_sold > 0 ? `, ${stats.n_sold.toLocaleString()} sold` : ""}`}
            </>
          ) : (
            " "
          )}
        </p>
      </div>
    </header>
  );
}
