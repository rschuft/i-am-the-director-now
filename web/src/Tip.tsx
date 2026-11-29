// Tips (post-S13 W42): the muted hint lines the page shows where they help, all hidden by Settings > General
// "Show tips". A tip never blocks or gates anything; the texts live in tipTexts.ts.

import { createContext, useContext } from "react";
import { tipText, type TipId } from "./tipTexts";

export interface TipsState {
  shown: boolean;
  setShown: (shown: boolean) => void;
}

export const TipsContext = createContext<TipsState>({ shown: true, setShown: () => undefined });

export function useTips(): TipsState {
  return useContext(TipsContext);
}

/** One tip line (nothing while tips are hidden). */
export function Tip({ id, className = "" }: { id: TipId; className?: string }) {
  const { shown } = useTips();
  if (!shown) return null;
  return (
    <p className={`tip ${className}`.trim()} data-testid={`tip-${id}`}>
      {tipText(id)}
    </p>
  );
}

/** A tooltip text while tips are shown (undefined otherwise). */
export function useTipTitle(id: TipId): string | undefined {
  const { shown } = useTips();
  return shown ? tipText(id) : undefined;
}
