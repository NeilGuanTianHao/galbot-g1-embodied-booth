import { Box } from "lucide-react";
import { useI18n, type Key } from "./i18n";
import type { Item } from "./state";

export function Label({ id, n }: { id: Key; n?: number | string }) {
  const [main, sub] = useI18n().split(id, n);
  return (
    <>
      {main}
      {sub && (
        <small className="aux" lang="zh-CN">
          {sub}
        </small>
      )}
    </>
  );
}
export function ItemPic({ item }: { item: Item }) {
  return item.image ? (
    <img src={item.image} alt="" />
  ) : (
    <span className={"pic p" + item.item_id.slice(-1)}>
      <Box />
    </span>
  );
}
