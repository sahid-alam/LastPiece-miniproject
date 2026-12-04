"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { ItemCard } from "@/components/ItemCard";
import { Notice } from "@/components/Notice";
import { api, ApiError, ms, type Item, type Options } from "@/lib/api";
import { useLive } from "@/lib/live";

const GENDERS = ["Women", "Men", "Unisex", "Girls", "Boys"];

export function SellForm() {
  const { refresh, stats } = useLive();
  const [options, setOptions] = useState<Options | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [listed, setListed] = useState<{ item: Item; encode_ms: number; index_add_ms: number } | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const formRef = useRef<HTMLFormElement>(null);

  useEffect(() => {
    api.options().then(setOptions, (e: ApiError) => setError(e.message));
  }, []);

  useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview]);

  function choose(f: File | undefined) {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setError("That file isn't a photo. Choose a JPG or PNG.");
      return;
    }
    setError(null);
    setFile(f);
    setPreview(URL.createObjectURL(f));
  }

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!file) {
      setError("Add a photo of the piece first.");
      return;
    }
    const form = new FormData(e.currentTarget);
    form.set("file", file);
    setBusy(true);
    setError(null);
    try {
      setListed(await api.sell(form));
      refresh();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  function another() {
    setListed(null);
    setFile(null);
    setPreview(null);
    formRef.current?.reset();
  }

  if (listed) {
    const { item } = listed;
    return (
      <div className="mt-10 grid max-w-3xl gap-8 sm:grid-cols-[12rem_1fr]">
        <ItemCard item={item} />
        <div className="space-y-4">
          <h2 className="text-2xl font-semibold tracking-tight">Listed. It&apos;s live.</h2>
          <p className="text-mute">
            FashionCLIP read the photo and the title in {ms(listed.encode_ms)}, and adding it to the search index took{" "}
            {ms(listed.index_add_ms)}. Nothing was retrained and nothing was rebuilt.
          </p>
          <div className="flex flex-wrap gap-3">
            <Link
              href={`/search?q=${encodeURIComponent(item.title)}`}
              className="rounded-full bg-thread px-5 py-2.5 font-medium text-white hover:bg-thread-dark"
            >
              Search for it
            </Link>
            <Link href={`/item/${item.item_id}`} className="rounded-full border border-ink/25 px-5 py-2.5 hover:border-ink">
              See its page
            </Link>
            <button onClick={another} className="rounded-full px-4 py-2.5 text-thread hover:underline">
              Sell another piece
            </button>
          </div>
        </div>
      </div>
    );
  }

  const disabled = stats ? !stats.search_ready : false;

  return (
    <form ref={formRef} onSubmit={submit} className="mt-10 grid gap-10 md:grid-cols-[18rem_1fr]">
      <div>
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            choose(e.dataTransfer.files[0]);
          }}
          className={`flex aspect-[3/4] w-full flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed bg-card p-6 text-center ${
            dragging ? "border-thread bg-thread/5" : "border-line hover:border-ink/40"
          }`}
        >
          {preview ? (
            // eslint-disable-next-line @next/next/no-img-element -- local object URL
            <img src={preview} alt="Your photo" className="photo h-full w-full" />
          ) : (
            <>
              <span className="font-medium">Add a photo</span>
              <span className="text-sm text-mute">Drop it here or click to choose. One photo, plain background works best.</span>
            </>
          )}
        </button>
        {preview && (
          <button type="button" onClick={() => inputRef.current?.click()} className="mt-2 text-sm text-thread hover:underline">
            Choose a different photo
          </button>
        )}
        <input ref={inputRef} type="file" accept="image/*" className="hidden" onChange={(e) => choose(e.target.files?.[0])} />
      </div>

      <div className="max-w-lg space-y-5">
        <Field label="What is it?" htmlFor="category">
          <Select id="category" name="category" required options={options?.category} placeholder="Choose a type" />
        </Field>
        <Field label="Colour" htmlFor="colour">
          <Select id="colour" name="colour" required options={options?.colour} placeholder="Choose a colour" />
        </Field>
        <div className="grid grid-cols-2 gap-4">
          <Field label="For" htmlFor="gender">
            <Select id="gender" name="gender" options={GENDERS} placeholder="Anyone" />
          </Field>
          <Field label="Occasion" htmlFor="usage">
            <Select id="usage" name="usage" options={options?.usage} placeholder="Any" />
          </Field>
        </div>
        <Field label="Brand" htmlFor="brand" hint="Optional">
          <input id="brand" name="brand" className={inputCls} placeholder="e.g. Levis" />
        </Field>
        <Field label="Title" htmlFor="title" hint="Optional. Without one, the title is built from the details above.">
          <input id="title" name="title" className={inputCls} placeholder="e.g. Vintage Levis Men Blue Washed Jeans" />
        </Field>

        {error && <Notice tone="error">{error}</Notice>}
        {disabled && (
          <Notice>Selling needs FashionCLIP, which isn&apos;t loaded. Start the shop with the real catalogue.</Notice>
        )}

        <button
          type="submit"
          disabled={busy || disabled}
          className="rounded-full bg-thread px-7 py-3 text-lg font-medium text-white hover:bg-thread-dark disabled:opacity-50"
        >
          {busy ? "Listing…" : "List this piece"}
        </button>
      </div>
    </form>
  );
}

const inputCls =
  "h-11 w-full rounded-lg border border-line bg-card px-3 outline-none focus:border-thread placeholder:text-mute/70";

function Field({ label, htmlFor, hint, children }: { label: string; htmlFor: string; hint?: string; children: React.ReactNode }) {
  return (
    <div>
      <label htmlFor={htmlFor} className="mb-1.5 block text-sm font-medium">
        {label}
      </label>
      {children}
      {hint && <p className="mt-1 text-xs text-mute">{hint}</p>}
    </div>
  );
}

function Select({
  id,
  name,
  options,
  placeholder,
  required,
}: {
  id: string;
  name: string;
  options?: string[];
  placeholder: string;
  required?: boolean;
}) {
  return (
    <select id={id} name={name} required={required} defaultValue="" className={inputCls}>
      <option value="" disabled={required}>
        {placeholder}
      </option>
      {options?.map((o) => (
        <option key={o} value={o}>
          {o}
        </option>
      ))}
    </select>
  );
}
