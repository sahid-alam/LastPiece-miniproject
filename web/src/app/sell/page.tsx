import { SellForm } from "./SellForm";

export default function SellPage() {
  return (
    <div className="pt-10">
      <h1 className="text-3xl font-semibold tracking-tight">Sell a piece</h1>
      <p className="mt-2 max-w-xl text-mute">
        Add one photo and a few details. Your piece can be found by search and shown as a recommendation as soon as
        it&apos;s listed, before anyone has looked at it, clicked it or bought anything like it.
      </p>
      <SellForm />
    </div>
  );
}
