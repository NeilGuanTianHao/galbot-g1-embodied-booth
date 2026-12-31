import { createContext, useContext, useEffect, useMemo, useState } from "react";
import { pair, codeKey, eventText, type Key } from "./terminology";
import type { Message, Item } from "../state";
export type { Key };
export const languages = ["zh-CN", "en-US", "bilingual"] as const;
export type Language = (typeof languages)[number];
export type Role = "operator" | "display";
export const defaults: Record<Role, Language> = {
  operator: "zh-CN",
  display: "bilingual",
};
export const storageKey = (role: Role) => "galbot.language." + role;
export function validLanguage(role: Role, value: string | null): Language {
  return languages.find((l) => l === value) ?? defaults[role];
}
export function useLanguage(role: Role) {
  const key = storageKey(role);
  const [language, set] = useState<Language>(() => {
    try {
      return validLanguage(role, localStorage.getItem(key));
    } catch {
      return defaults[role];
    }
  });
  function change(next: Language) {
    set(next);
    try {
      localStorage.setItem(key, next);
    } catch {
      /* session-only when storage is unavailable */
    }
  }
  useEffect(() => {
    function sync(e: StorageEvent) {
      if (e.key === key || e.key === null) set(validLanguage(role, e.newValue));
    }
    window.addEventListener("storage", sync);
    return () => window.removeEventListener("storage", sync);
  }, [key, role]);
  return [language, change] as const;
}
export const Locale = createContext<Language>("bilingual");
export function translator(language: Language) {
  const bi = language === "bilingual";
  function parts(value: Message) {
    return [
      language === "zh-CN" ? value.zh : value.en,
      bi && value.zh !== value.en ? value.zh : "",
    ] as const;
  }
  function join(value: Message) {
    return parts(value).filter(Boolean).join(" · ");
  }
  function format(key: Key, n?: string | number) {
    const value = pair(key);
    return n === undefined
      ? value
      : {
          en: value.en.replace("{n}", String(n)),
          zh: value.zh.replace("{n}", String(n)),
        };
  }
  function t(key: Key, n?: string | number) {
    return join(format(key, n));
  }
  function split(key: Key, n?: string | number) {
    return parts(format(key, n));
  }
  function code(id: string) {
    return t(codeKey(id));
  }
  function item(v: Item) {
    return parts({ en: v.name_en, zh: v.name_zh });
  }
  function message(v: { stage: string; message: Message }) {
    return parts(eventText(v.stage, v.message));
  }
  return { language, bi, t, split, parts, code, item, message };
}
export function useI18n() {
  const lang = useContext(Locale);
  return useMemo(() => translator(lang), [lang]);
}
