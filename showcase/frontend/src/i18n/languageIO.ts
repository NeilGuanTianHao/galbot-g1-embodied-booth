import codes from "../../../config/speech_languages.json";
import type { Key } from "./terminology";

export const languageNames = codes as Record<keyof typeof codes, Key>;
export type ChannelName = "input_language" | "output_language";
export type LanguageReading = {
  code: string | null;
  status: string;
  source: "asr" | "tts";
};

const input = {
  WAITING_FOR_INPUT: "awaitInput",
  DETECTING: "languageDetecting",
  IDENTIFIED: "languageIdentified",
  UNKNOWN: "unknownLanguage",
  ERROR: "recognitionError",
  NOT_CONFIGURED: "languageUnconfigured",
} as const satisfies Record<string, Key>;
const output = {
  WAITING_FOR_OUTPUT: "awaitOutput",
  PREPARING: "languagePreparing",
  SPEAKING: "languageSpeaking",
  COMPLETED: "languageCompleted",
  UNKNOWN: "unknownLanguage",
  ERROR: "outputError",
  NOT_CONFIGURED: "languageUnconfigured",
} as const satisfies Record<string, Key>;

export function describeLanguage(
  channel: ChannelName,
  reading?: LanguageReading,
) {
  const statuses: Record<string, Key> =
    channel === "input_language" ? input : output;
  const status = reading?.status ?? "NOT_CONFIGURED";
  const label: Key = Object.hasOwn(statuses, status)
    ? statuses[status]
    : "unknownLanguage";
  const code = reading?.code;
  const hasName =
    label === "languageIdentified" ||
    label === "languageSpeaking" ||
    label === "languageCompleted" ||
    (label === "languagePreparing" && code);
  if (!hasName) return { primary: label, secondary: null };
  if (!code || !Object.hasOwn(languageNames, code))
    return { primary: "unknownLanguage" as const, secondary: null };
  return {
    primary: languageNames[code as keyof typeof codes],
    secondary: label,
  };
}
