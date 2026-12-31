import { useLayoutEffect, useRef } from "react";
import {
  AudioLines,
  MessageCircle,
  MessagesSquare,
  Radio,
  CircleAlert,
} from "lucide-react";
import { useI18n, type Key } from "./i18n";
import { languageNames } from "./i18n/languageIO";
import type { Snapshot, ConversationMessage, VoiceStatus } from "./state";

const states: Record<VoiceStatus, Key> = {
  IDLE: "chatIdle",
  LISTENING: "chatListening",
  TRANSCRIBING: "chatTranscribing",
  THINKING: "chatThinking",
  GENERATING_RESPONSE: "chatGenerating",
  SPEAKING: "chatSpeaking",
  ERROR: "chatError",
};
const speechStates: Record<ConversationMessage["status"], Key> = {
  PARTIAL: "partialText",
  FINAL: "asrFinal",
  READY: "ttsReady",
  SPEAKING: "ttsSpeaking",
  COMPLETED: "ttsDone",
  FAILED: "ttsFailed",
};
const time = new Intl.DateTimeFormat("en-GB", {
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hourCycle: "h23",
});

function Bubble({
  message,
  orderInput,
}: {
  message: ConversationMessage;
  orderInput: boolean;
}) {
  const { t } = useI18n();
  const user = message.role === "user";
  const lang = message.language;
  const name =
    lang && Object.hasOwn(languageNames, lang)
      ? languageNames[lang as keyof typeof languageNames]
      : "unknownLanguage";
  const text = (
    <span className="speech-text" dir="auto" lang={lang ?? ""} translate="no">
      {message.content}
    </span>
  );
  return (
    <div
      className={"utterance " + message.role}
      data-task={message.task_id}
      data-id={message.message_id}
      data-turn={message.turn_id}
      data-status={message.status}
    >
      <div className="message-meta">
        <strong>{t(user ? "userInput" : "speakerG1")}</strong>
        <span title={t(name)}>
          {lang === "zh-CN" ? t("mandarinShort") : t(name)}
        </span>
        <span className="channel-phase">{t(speechStates[message.status])}</span>
        <time dateTime={message.timestamp}>
          {time.format(new Date(message.timestamp))}
        </time>
        <small>{t(message.mock ? "mockTag" : "LIVE")}</small>
      </div>
      <div className="bubble">{orderInput ? <bdi>“{text}”</bdi> : text}</div>
    </div>
  );
}

export function LiveConversation({
  s,
  online,
}: {
  s: Snapshot;
  online: boolean;
}) {
  const { split, t, language } = useI18n();
  const log = useRef<HTMLDivElement>(null);
  const messages = s.conversation?.messages ?? [];
  const latest = messages.at(-1);
  const status = s.conversation?.status ?? "IDLE";
  const Icon =
    status === "ERROR" ? CircleAlert : status === "IDLE" ? Radio : AudioLines;
  const [title, sub] = split("liveConversation");
  const [waiting, waitingSub] = split("waitingConversation");
  useLayoutEffect(() => {
    const box = log.current;
    if (!box) return;
    const follow = () => {
      box.scrollTop = box.scrollHeight;
    };
    follow();
    const observer = new ResizeObserver(follow);
    observer.observe(box);
    return () => observer.disconnect();
  }, [
    language,
    s.conversation?.session_id,
    messages.length,
    latest?.message_id,
    latest?.content,
  ]);
  return (
    <section className="conversation" aria-labelledby="conversation-title">
      <div className="panelHead">
        <h2 id="conversation-title">
          <MessagesSquare />
          {title}
          {sub && (
            <small className="aux" lang="zh-CN">
              {sub}
            </small>
          )}
        </h2>
        <span>
          {t(
            !online
              ? "STALE"
              : s.conversation?.mock === false
                ? "LIVE"
                : "mockTag",
          )}
        </span>
      </div>
      <div
        className="chat-log"
        tabIndex={0}
        ref={log}
        role="log"
        aria-label={t("liveConversation")}
        aria-live="polite"
      >
        {messages.length ? (
          messages.map((message) => (
            <Bubble
              key={message.message_id}
              message={message}
              orderInput={
                message.role === "user" &&
                message.turn_id === (s.trace?.turn_id ?? s.order?.task_id)
              }
            />
          ))
        ) : (
          <div className="chat-empty">
            <MessageCircle />
            <b>{waiting}</b>
            {waitingSub && <small lang="zh-CN">{waitingSub}</small>}
          </div>
        )}
      </div>
      <div
        className="voice-state"
        data-state={online ? status : "RECONNECTING"}
        role="status"
      >
        <Icon />
        {online ? t(states[status]) : t("RECONNECTING")}
      </div>
    </section>
  );
}
