import { useId, useMemo, useState, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";

export interface ColumnDef<T> {
  key: string;
  label: string;
  align?: "left" | "right" | "center";
  sortable?: boolean;
  type?: "string" | "number";
  sortValue?: (row: T) => string | number;
  render: (row: T) => ReactNode;
  isRowHeader?: boolean;
}

interface SortableTableProps<T> {
  caption: string;
  rows: T[];
  rowKey: (row: T) => string;
  columns: ColumnDef<T>[];
  defaultSortKey?: string;
  defaultSortDir?: "ascending" | "descending";
  onRowClick?: (row: T) => void;
  emptyMessage?: string;
}

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

export function SortableTable<T>({
  caption,
  rows,
  rowKey,
  columns,
  defaultSortKey,
  defaultSortDir = "descending",
  onRowClick,
  emptyMessage = "No matching rows.",
}: SortableTableProps<T>) {
  const captionId = useId();
  const [sortKey, setSortKey] = useState<string | null>(defaultSortKey ?? null);
  const [sortDir, setSortDir] = useState<"ascending" | "descending">(defaultSortDir);
  const [statusMsg, setStatusMsg] = useState("");

  const sortedRows = useMemo(() => {
    if (!sortKey) return rows;
    const col = columns.find((c) => c.key === sortKey);
    if (!col || !col.sortValue) return rows;
    const factor = sortDir === "ascending" ? 1 : -1;
    return [...rows].sort((a, b) => {
      const va = col.sortValue!(a);
      const vb = col.sortValue!(b);
      if (col.type === "number") {
        return factor * (Number(va) - Number(vb));
      }
      return factor * collator.compare(String(va), String(vb));
    });
  }, [rows, columns, sortKey, sortDir]);

  function handleSort(col: ColumnDef<T>) {
    const nextDir: "ascending" | "descending" =
      sortKey === col.key
        ? sortDir === "ascending"
          ? "descending"
          : "ascending"
        : col.type === "number"
          ? "descending"
          : "ascending";
    setSortKey(col.key);
    setSortDir(nextDir);
    setStatusMsg(`Sorted by ${col.label}, ${nextDir}, ${rows.length} rows`);
  }

  return (
    <div className="relative rounded-xl border border-slate-800 bg-slate-900/60">
      <div role="status" className="sr-status">
        {statusMsg}
      </div>
      <div
        tabIndex={0}
        role="region"
        aria-labelledby={captionId}
        className="table-wrapper thin-scroll"
      >
        <table className="stats-table text-sm">
          <caption id={captionId} className="sr-status">
            {caption}
          </caption>
          <thead className="bg-slate-900 text-xs uppercase tracking-wider text-slate-400">
            <tr>
              {columns.map((col) => {
                const isSorted = sortKey === col.key;
                const alignCls =
                  col.align === "right"
                    ? "text-right"
                    : col.align === "center"
                      ? "text-center"
                      : "text-left";
                const justifyCls =
                  col.align === "right"
                    ? "justify-end"
                    : col.align === "center"
                      ? "justify-center"
                      : "justify-start";
                return (
                  <th
                    key={col.key}
                    scope="col"
                    aria-sort={isSorted ? sortDir : undefined}
                    className={`border-b border-slate-800 font-semibold whitespace-nowrap ${alignCls} ${
                      col.sortable ? "" : "px-3 py-2.5"
                    }`}
                  >
                    {col.sortable && col.sortValue ? (
                      <button
                        type="button"
                        aria-description="Sortable"
                        onClick={() => handleSort(col)}
                        className={justifyCls}
                      >
                        <span>{col.label}</span>
                        <ChevronDown className="h-3.5 w-3.5 sort-icon shrink-0" aria-hidden="true" />
                      </button>
                    ) : (
                      col.label
                    )}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {sortedRows.length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="px-4 py-8 text-center text-slate-400">
                  {emptyMessage}
                </td>
              </tr>
            ) : (
              sortedRows.map((row) => (
                <tr
                  key={rowKey(row)}
                  onClick={onRowClick ? () => onRowClick(row) : undefined}
                  className={
                    onRowClick
                      ? "hover:bg-slate-800/60 cursor-pointer transition-colors"
                      : "hover:bg-slate-800/35 transition-colors"
                  }
                >
                  {columns.map((col) => {
                    const alignCls =
                      col.align === "right"
                        ? "text-right"
                        : col.align === "center"
                          ? "text-center"
                          : "text-left";
                    if (col.isRowHeader) {
                      return (
                        <th
                          key={col.key}
                          scope="row"
                          className={`px-3 py-2.5 font-medium text-slate-100 bg-slate-900/95 whitespace-nowrap ${alignCls}`}
                        >
                          {col.render(row)}
                        </th>
                      );
                    }
                    return (
                      <td key={col.key} className={`px-3 py-2.5 whitespace-nowrap ${alignCls}`}>
                        {col.render(row)}
                      </td>
                    );
                  })}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
