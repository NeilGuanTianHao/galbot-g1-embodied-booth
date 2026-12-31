import { it, expect } from "vitest";
import { describeLanguage, languageNames } from "./languageIO";
import { translator } from "./index";

it("maps every supported code to a translated name without using the UI language as input", () => {
  const expected = {
    "zh-CN": ["Chinese (Mandarin)", "中文（普通话）"],
    "en-US": ["English", "英语"],
    "en-GB": ["English (UK)", "英语（英国）"],
    "ja-JP": ["Japanese", "日语"],
    "ko-KR": ["Korean", "韩语"],
    "fr-FR": ["French", "法语"],
    "de-DE": ["German", "德语"],
  };
  expect(Object.keys(languageNames).sort()).toEqual(
    Object.keys(expected).sort(),
  );
  for (const [code, pair] of Object.entries(expected)) {
    for (const value of [
      describeLanguage("input_language", {
        code,
        status: "IDENTIFIED",
        source: "asr",
      }),
      describeLanguage("output_language", {
        code,
        status: "SPEAKING",
        source: "tts",
      }),
    ]) {
      expect(translator("bilingual").split(value.primary)).toEqual(pair);
      expect(translator("zh-CN").t(value.primary)).toBe(pair[1]);
      expect(translator("en-US").t(value.primary)).toBe(pair[0]);
    }
  }
});
it("never invents a language for an old snapshot, unknown code, or missing code", () => {
  expect(describeLanguage("input_language").primary).toBe(
    "languageUnconfigured",
  );
  for (const code of [null, "es-ES", "__proto__"]) {
    expect(
      describeLanguage("output_language", {
        code,
        status: "COMPLETED",
        source: "tts",
      }).primary,
    ).toBe("unknownLanguage");
  }
});
it("keeps language completion and faults distinct from mission status", () => {
  expect(
    describeLanguage("output_language", {
      code: "ko-KR",
      status: "COMPLETED",
      source: "tts",
    }),
  ).toEqual({ primary: "korean", secondary: "languageCompleted" });
  expect(
    describeLanguage("input_language", {
      code: "fr-FR",
      status: "ERROR",
      source: "asr",
    }).primary,
  ).toBe("recognitionError");
  expect(
    describeLanguage("output_language", {
      code: "en-US",
      status: "ERROR",
      source: "tts",
    }).primary,
  ).toBe("outputError");
});
