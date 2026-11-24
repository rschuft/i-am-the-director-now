import { describe, expect, it } from "vitest";
import { lossPath, lossSummary, movingAverage, newestFirst } from "./castRules";

describe("newestFirst (post-S13 C2a)", () => {
  it("orders the photos by position, newest first, without changing the input", () => {
    const photos = [{ position: 1, id: "a" }, { position: 3, id: "c" }, { position: 2, id: "b" }];
    expect(newestFirst(photos).map((p) => p.id)).toEqual(["c", "b", "a"]);
    expect(photos.map((p) => p.id)).toEqual(["a", "c", "b"]);
  });
});

describe("the loss curve (post-S13 C2a)", () => {
  const points: [number, number][] = [[1, 1.0], [2, 0.8], [3, 0.6], [4, 0.4]];

  it("averages each point with the ones before it", () => {
    const got = movingAverage(points, 2);
    expect(got.map((p) => p[0])).toEqual([1, 2, 3, 4]);
    [1.0, 0.9, 0.7, 0.5].forEach((v, i) => expect(got[i][1]).toBeCloseTo(v, 9));
    expect(movingAverage(points, 1)).toEqual(points);
    expect(movingAverage([], 5)).toEqual([]);
  });

  it("draws steps left to right and the loss bottom to top", () => {
    expect(lossPath(points, 300, 100)).toBe("M0.0,0.0 L100.0,33.3 L200.0,66.7 L300.0,100.0");
    expect(lossPath(points, 300, 100, 0, 2)).toBe("M0.0,50.0 L100.0,60.0 L200.0,70.0 L300.0,80.0");
    expect(lossPath([], 300, 100)).toBe("");
    expect(lossPath([[5, 0.5]], 300, 100)).toBe("M150.0,50.0");
  });

  it("summarizes the trend from start to end", () => {
    expect(lossSummary(points, 2)).toBe("loss 1.000 → 0.500");
    expect(lossSummary([], 2)).toBeNull();
  });
});
