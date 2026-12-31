import { Languages, AudioLines, Volume2 } from "lucide-react";
import { motion } from "framer-motion";
import type { Snapshot } from "./state";
import { useI18n } from "./i18n";
import {
  describeLanguage,
  type ChannelName,
  type LanguageReading,
} from "./i18n/languageIO";
import "./language-interaction.css";

function Reading({
  channel,
  reading,
}: {
  channel: ChannelName;
  reading?: LanguageReading;
}) {
  const { split, t } = useI18n();
  const { primary, secondary } = describeLanguage(channel, reading);
  const [name, translation] = split(primary);
  const Icon = channel === "input_language" ? AudioLines : Volume2;
  const [label, sub] = split(channel);
  return (
    <div
      className="io-channel"
      data-channel={channel}
      aria-live="polite"
      aria-atomic="true"
    >
      <h3>
        <Icon aria-hidden />
        {label}
        {sub && <small lang="zh-CN">{sub}</small>}
      </h3>
      <motion.div
        key={primary + secondary}
        initial={{ opacity: 0.7 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.2 }}
        className="io-value"
        data-state={primary}
      >
        <strong>{name}</strong>
        {translation && <span lang="zh-CN">{translation}</span>}
        {secondary && <small>{t(secondary)}</small>}
      </motion.div>
    </div>
  );
}

export function LanguageInteraction({ s }: { s: Snapshot }) {
  const { split, t } = useI18n();
  const [title, sub] = split("interactionTitle");
  return (
    <div className="language-io" aria-labelledby="language-title">
      <div className="io-head">
        <h2 id="language-title">
          <Languages aria-hidden />
          {title}
          {sub && <small lang="zh-CN">{sub}</small>}
        </h2>
        {s.mode === "mock" && <span>{t("mockTag")}</span>}
      </div>
      <div className="io-card">
        <Reading channel="input_language" reading={s.input_language} />
        <Reading channel="output_language" reading={s.output_language} />
      </div>
    </div>
  );
}
