import { Suspense } from "react";
import { GridSkeleton } from "@/components/ItemCard";
import { SearchResults } from "./SearchResults";

export default function SearchPage() {
  return (
    <Suspense fallback={<div className="pt-10"><GridSkeleton n={12} /></div>}>
      <SearchResults />
    </Suspense>
  );
}
