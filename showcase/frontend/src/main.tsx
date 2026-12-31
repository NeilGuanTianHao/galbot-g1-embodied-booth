import "@fontsource-variable/inter/index.css";
import "@fontsource/jetbrains-mono/latin-500.css";
import { useEffect } from "react";
import { createRoot } from "react-dom/client";
import { MotionConfig } from "framer-motion";
import { useFeed } from "./state";
import { Display } from "./Display";
import { Operator } from "./Operator";
import { Locale, languages, translator, useLanguage } from "./i18n";
import "./style.css";
import "./operator.css";
import "./languages.css";
import "./conversation.css";
import "./brain.css";
const role = location.pathname.startsWith("/display") ? "display" : "operator";
import "./integrated.css";
const locationUrl = new URL(location.href);
if (locationUrl.searchParams.has("halo")) {
  locationUrl.searchParams.delete("halo");
  history.replaceState(null, "", locationUrl);
}
function App() {
  const [lang, set] = useLanguage(role);
  const { s, online, logs } = useFeed(role);
  const { t } = translator(lang);
  useEffect(() => {
    document.documentElement.lang = lang === "zh-CN" ? lang : "en-US";
    document.documentElement.dataset.language = lang;
    document.title =
      role === "display"
        ? "娃娃抓取展台"
        : "娃娃抓取展台 · " + translator(lang).t("console");
    function key(e: KeyboardEvent) {
      if (
        role === "display" &&
        e.key.toLowerCase() === "l" &&
        !e.ctrlKey &&
        !e.altKey &&
        !e.metaKey &&
        !e.repeat
      )
        set(languages[(languages.indexOf(lang) + 1) % languages.length]);
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [lang, set]);
  const Page = role === "display" ? Display : Operator;
  return (
    <Locale.Provider value={lang}>
      <MotionConfig reducedMotion="user">
        {s ? (
          <>
            <Page s={s} online={online} logs={logs} changeLanguage={set} />
          </>
        ) : (
          <div className="loading">
            {t("mock")}　·　{t("RECONNECTING")}
          </div>
        )}
      </MotionConfig>
    </Locale.Provider>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
