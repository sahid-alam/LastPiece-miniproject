import { Suspense } from "react";
import { HowItWorks } from "./HowItWorks";

export default function HowItWorksPage() {
  return (
    <div className="pt-10">
      <h1 className="text-3xl font-semibold tracking-tight">How it works</h1>
      <p className="mt-2 max-w-2xl text-mute">
        Follow one search through the pipeline, one stage at a time. Every number on this page is measured live on this
        shop&apos;s catalogue. The &ldquo;already sold&rdquo; setting acts on a private copy of the stock, so nothing here
        changes the shop.
      </p>
      <Suspense fallback={null}>
        <HowItWorks />
      </Suspense>
    </div>
  );
}
