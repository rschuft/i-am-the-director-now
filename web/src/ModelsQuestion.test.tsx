// The one question every operation asks before it downloads a model it needs, and the download bar's words
// (models/downloads.py). The real component is rendered to static markup, in memory.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import {
  declineLabel,
  downloadPurpose,
  finishedOperation,
  isWaiting,
  licenseLinks,
  type ModelsOfferLike,
  modelsOfferFrom,
  WAITING_DIRECTION,
  WAITING_HOLD,
  WAITING_IDENTITY,
  WAITING_PICTURE,
  WAITING_SCENE,
} from "./downloadRules";
import { ModelsQuestion } from "./ModelsQuestion";

const LENGTH: ModelsOfferLike = {
  operation: "length",
  subject: "Automatic segment lengths",
  models: [{ label: "LTX-2.5 length model", size_text: "4 MB", drive: "D:", free_bytes: 120_300_000_000 }],
  enough_space: true,
  text: "Automatic segment lengths need a model that isn't downloaded yet: LTX-2.5 length model (4 MB). Download it now?",
  no_text: "No: this scene renders every segment at 10 s, and its notes say so.",
  space_text: null,
};

function render(offer: ModelsOfferLike, testid = "models-question", decline?: string): string {
  return renderToStaticMarkup(<ModelsQuestion offer={offer} testid={testid} decline={decline} onDownload={() => undefined} onDecline={() => undefined} />);
}

describe("the one question every operation asks", () => {
  it("lists each model with its size and free space, says what No means, and offers Download and No", () => {
    const html = render(LENGTH);
    expect(html).toContain('data-testid="models-question"');
    expect(html).toContain('data-operation="length"');
    expect(html).toContain("LTX-2.5 length model · 4 MB · D: has 120.3 GB free");
    expect(html).toContain('data-testid="models-question-no"');
    expect(html).toContain("renders every segment at 10 s");
    expect(html).toMatch(/data-testid="models-question-download"[^>]*>Download</);
    expect(html).toMatch(/data-testid="models-question-cancel"[^>]*>No</);
  });

  it("has no Download without the space, only the space needed and Settings > Storage", () => {
    const html = render({ ...LENGTH, enough_space: false, space_text: "Not enough free space … (Settings → Storage …)" });
    expect(html).not.toContain("models-question-download");
    expect(html).toContain('data-testid="models-question-space"');
    expect(html).toContain('data-enough="false"');
  });

  it("is the training's question too, with its own test ids and Cancel (W11's)", () => {
    const html = render({ ...LENGTH, operation: "training", no_text: "No training starts." }, "actor-train-confirm", "Cancel");
    expect(html).toContain('data-testid="actor-train-confirm-text"');
    expect(html).toContain('data-testid="actor-train-confirm-model"');
    expect(html).not.toContain("actor-train-confirm-no"); // the panel says it already
    expect(html).toMatch(/data-testid="actor-train-confirm-cancel"[^>]*>Cancel</);
  });

  it("words the decline by what it means: No where the operation goes on without the model, else Cancel", () => {
    expect(declineLabel(LENGTH)).toBe("No");
    expect(declineLabel({ ...LENGTH, operation: "hold" })).toBe("No");
    expect(declineLabel({ ...LENGTH, operation: "detection" })).toBe("No");
    for (const op of ["training", "sheet", "generate", "fit", "identity", "scene-model"]) {
      expect(declineLabel({ ...LENGTH, operation: op })).toBe("Cancel");
    }
    expect(declineLabel({ ...LENGTH, operation: "length", operations: ["length", "scene-model"] })).toBe("No");
  });
});

describe("the download's state on the page", () => {
  it("finds the question in a refusal and in an answer that asks, and nothing else", () => {
    expect(modelsOfferFrom({ detail: "x", models_needed: LENGTH })).toBe(LENGTH);
    expect(modelsOfferFrom({ actors: [], models_needed: LENGTH })).toBe(LENGTH); // a photo added: it asks
    expect(modelsOfferFrom({ models_needed: null })).toBeNull();
  });

  it("knows a request that only started its download", () => {
    expect(isWaiting({ download: { running: true }, waiting: true })).toBe(true);
    expect(isWaiting({ revision: 3 })).toBe(false);
    expect(isWaiting(null)).toBe(false);
  });

  it("says what a download is for", () => {
    expect(downloadPurpose({ running: true, state: "downloading", subject: "Automatic segment lengths" })).toBe("For automatic segment lengths");
    expect(downloadPurpose({ running: true, state: "downloading", subject: "Face detection" })).toBe("For face detection");
    expect(downloadPurpose({ running: true, state: "downloading" })).toBeNull();
  });

  it("sees a download end well (then the page reloads), but not a failure or a cancel", () => {
    const running = { running: true, state: "downloading", operation: "hold" };
    expect(finishedOperation(running, null)).toBe("hold");
    expect(finishedOperation(running, { running: false, state: "failed", operation: "hold" })).toBeNull();
    expect(finishedOperation(running, { running: false, state: "cancelled", operation: "hold" })).toBeNull();
    expect(finishedOperation(running, running)).toBeNull();
    expect(finishedOperation(null, null)).toBeNull();
  });

  it("speaks plain words while an operation waits (no terminal command)", () => {
    for (const text of [WAITING_DIRECTION, WAITING_SCENE, WAITING_HOLD, WAITING_IDENTITY, WAITING_PICTURE]) {
      expect(text).toMatch(/^Downloading /);
      expect(text).not.toMatch(/python|bootstrap|--bundle|restart the app/i);
    }
  });
});

describe("the license and sign-in steps (W16c)", () => {
  const GATED: ModelsOfferLike = {
    ...LENGTH,
    operation: "video",
    models: [{ label: "LTX-2.5 video model", size_text: "71.1 GB", drive: "D:", free_bytes: 812_400_000_000 }],
    licenses: [{ repo: "Lightricks/LTX-2.5", url: "https://huggingface.co/Lightricks/LTX-2.5" }],
  };

  it("lists each gated repository with an Open license page button: a link opened in the browser, never text", () => {
    const html = render(GATED);
    expect(html).toMatch(/<a[^>]*href="https:\/\/huggingface.co\/Lightricks\/LTX-2.5"[^>]*target="_blank"[^>]*rel="noopener noreferrer"[^>]*>Open license page<\/a>/);
    expect(html).not.toMatch(/>https:\/\/huggingface/); // the address is not shown as text
    expect(html).toMatch(/data-testid="models-question-download"[^>]*>Download</);
  });

  it("after a yes without a sign-in: the reason, a password field cleared after use, the tokens page, Check again", () => {
    const html = render({ ...GATED, access: { state: "not_signed_in", text: "This PC is not signed in to Hugging Face …" } });
    expect(html).toContain('data-testid="models-question-access"');
    expect(html).toMatch(/<input[^>]*type="password"[^>]*data-testid="models-question-sign-in-token"/);
    expect(html).toMatch(/href="https:\/\/huggingface.co\/settings\/tokens"[^>]*target="_blank"/);
    expect(html).toMatch(/data-testid="models-question-download"[^>]*>Check again</);
    expect(html).not.toMatch(/auth login/);
  });

  it("a license not accepted: only its page, no sign-in field", () => {
    const offer: ModelsOfferLike = {
      ...GATED,
      licenses: [...GATED.licenses!, { repo: "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients", url: "https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients" }],
      access: {
        state: "license",
        text: "The license for Lightricks/LTX-2.5 is not accepted yet …",
        repos: [
          { repo: "Lightricks/LTX-2.5", url: "https://huggingface.co/Lightricks/LTX-2.5", accepted: false },
          { repo: "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients", url: "https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients", accepted: true },
        ],
      },
    };
    expect(licenseLinks(offer).map((l) => l.repo)).toEqual(["Lightricks/LTX-2.5"]);
    const html = render(offer);
    expect(html).not.toContain("models-question-sign-in-token");
    expect(html.match(/Open license page/g)).toHaveLength(1);
  });
});
