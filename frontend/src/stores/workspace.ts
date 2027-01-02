import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { z } from "zod";
import type { exchange, ResearchDocument, Source } from "../lib/api/contracts";

export type LibraryPaper = ResearchDocument & {
  arxivId?: string;
  discoveryTitle?: string;
};
export type Exchange = z.infer<typeof exchange>;
type Workspace = {
  library: LibraryPaper[];
  selected: string[];
  exchanges: Exchange[];
  activeExchange: string | null;
  evidence: Source | null;
  inspectorOpen: boolean;
  theme: "light" | "dark";
  addPaper: (paper: LibraryPaper) => void;
  removePaper: (id: string) => void;
  togglePaper: (id: string) => void;
  loadWorkspace: (library: LibraryPaper[], exchanges: Exchange[]) => void;
  clearWorkspace: () => void;
  saveExchange: (exchange: Exchange) => void;
  openExchange: (id: string | null) => void;
  inspect: (source: Source) => void;
  toggleInspector: () => void;
  setTheme: (theme: Workspace["theme"]) => void;
};

export const paperTitle = (paper: LibraryPaper) =>
  paper.discoveryTitle || paper.metadata.title.trim() || paper.filename;

export const sourceDocumentId = (source: Source) =>
  "asset" in source ? source.asset.document_id : source.document_id;

export const useWorkspace = create<Workspace>()(
  persist(
    (set) => ({
      library: [],
      selected: [],
      exchanges: [],
      activeExchange: null,
      evidence: null,
      inspectorOpen:
        typeof matchMedia !== "function" ||
        matchMedia("(min-width: 1050px)").matches,
      theme: "light",
      addPaper: (paper) =>
        set(({ library }) => {
          const existing = library.find(
            (item) => item.document_id === paper.document_id,
          );
          return {
            library: [
              { ...existing, ...paper },
              ...library.filter(
                (item) => item.document_id !== paper.document_id,
              ),
            ],
          };
        }),
      removePaper: (id) =>
        set(({ library, selected }) => ({
          library: library.filter((paper) => paper.document_id !== id),
          selected: selected.filter((paper) => paper !== id),
        })),
      loadWorkspace: (library, exchanges) =>
        set(({ selected }) => ({
          library,
          exchanges,
          selected: selected.filter((id) =>
            library.some((paper) => paper.document_id === id),
          ),
        })),
      clearWorkspace: () =>
        set({
          library: [],
          exchanges: [],
          selected: [],
          activeExchange: null,
          evidence: null,
        }),
      togglePaper: (id) =>
        set(({ selected }) => ({
          selected: selected.includes(id)
            ? selected.filter((item) => item !== id)
            : [...selected, id],
        })),
      saveExchange: (exchange) =>
        set(({ exchanges }) => ({
          exchanges: [exchange, ...exchanges],
          activeExchange: exchange.id,
          evidence: null,
        })),
      openExchange: (id) => set({ activeExchange: id, evidence: null }),
      inspect: (evidence) => set({ evidence, inspectorOpen: true }),
      toggleInspector: () =>
        set(({ inspectorOpen }) => ({ inspectorOpen: !inspectorOpen })),
      setTheme: (theme) => set({ theme }),
    }),
    {
      name: "researchlens-preferences",
      partialize: ({ theme }) => ({ theme }),
    },
  ),
);
