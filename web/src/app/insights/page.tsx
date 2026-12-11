import { Insights } from "./Insights";

export default function InsightsPage() {
  return (
    <div className="pt-10">
      <h1 className="text-3xl font-semibold tracking-tight">Insights</h1>
      <p className="mt-2 max-w-xl text-mute">
        How this shop session is going. In single-unit resale the question that matters is not whether shoppers clicked,
        but whether every piece gets seen by someone.
      </p>
      <Insights />
    </div>
  );
}
