import { Suspense } from "react";
import { GridSkeleton } from "@/components/ItemCard";
import { ItemRoute } from "./ItemView";

export default function ItemPage() {
  return (
    <Suspense fallback={<div className="pt-10"><GridSkeleton n={5} dense /></div>}>
      <ItemRoute />
    </Suspense>
  );
}
