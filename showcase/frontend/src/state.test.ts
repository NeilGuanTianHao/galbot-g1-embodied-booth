import { it, expect } from "vitest";
import { newer } from "./state";
const latest = { sequence: 17, stage: "COMPLETED" };
it("accepts first snapshot", () =>
  expect(newer(undefined, latest)).toBe(latest));
it("ignores duplicate delivery", () =>
  expect(newer(latest, { ...latest })).toBe(latest));
it("rejects late responses", () =>
  expect(newer(latest, { sequence: 16, stage: "RUNNING" })).toBe(latest));
it("accepts a newer reset", () =>
  expect(newer(latest, { sequence: 18, stage: "IDLE" }).stage).toBe("IDLE"));
