import { Suspense } from "react";
import { SearchBar } from "@/components/SearchBar";
import { HomeFeed } from "./HomeFeed";

export default function Home() {
  return (
    <>
      <section className="pb-10 pt-14 sm:pt-20">
        <h1 className="max-w-3xl text-[clamp(2.4rem,6vw,4.4rem)] font-bold leading-[1.02] tracking-[-0.03em]">
          Every piece here is the only one.
        </h1>
        <p className="mt-5 max-w-xl text-lg text-mute">
          When it sells, it is gone for good. Search in your own words or with a photo, and you will only ever see
          what you can still buy.
        </p>
        <div className="mt-8 max-w-2xl">
          <Suspense fallback={<div className="h-14" />}>
            <SearchBar size="lg" />
          </Suspense>
        </div>
      </section>
      <HomeFeed />
    </>
  );
}
