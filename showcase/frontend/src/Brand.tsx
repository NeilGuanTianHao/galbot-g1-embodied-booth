import { useI18n } from "./i18n";
const artwork: Record<string, string> = {};
export function Brand() {
  const { t } = useI18n();
  return (
    <div className="brand">
      {[t("galbot")].map((name) => (
        <strong key={name}>
          {artwork[name] ? <img src={artwork[name]} alt={name} /> : name}
        </strong>
      ))}
    </div>
  );
}
export function Mode() {
  const { split } = useI18n();
  const [title, sub] = split("mock");
  return (
    <span className="mode">
      <i />
      {title}
      {sub && <small>{sub}</small>}
    </span>
  );
}
