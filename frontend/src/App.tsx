import { lazy, Suspense } from "react";
import { QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Toaster } from "sonner";
import { queryClient } from "./app/query";
import Shell from "./components/layout/Shell";
import { Empty, Pending } from "./components/shared/States";
import Session from "./features/auth/Session";
import Overview from "./features/dashboard/Overview";
import { useWorkspace } from "./stores/workspace";
const Inspector = lazy(() => import("./features/citations/Inspector"));
const Compare = lazy(() => import("./features/comparison/Compare"));
const Evaluation = lazy(() => import("./features/evaluation/Evaluation"));

const Research = lazy(() => import("./features/research/Research"));
const Reader = lazy(() => import("./features/pdf-reader/Reader"));
const Library = lazy(() => import("./features/library/Library"));
const Discover = lazy(() => import("./features/discovery/Discover"));
const Settings = lazy(() => import("./features/settings/Settings"));

function WorkspaceShell() {
  const evidence = useWorkspace((state) => state.evidence);
  return (
    <Shell
      inspector={
        evidence ? (
          <Suspense fallback={<Pending />}>
            <Inspector />
          </Suspense>
        ) : undefined
      }
    />
  );
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Session>
          <Routes>
            <Route element={<WorkspaceShell />}>
              <Route index element={<Overview />} />
              <Route path="library" element={<Library />} />
              <Route path="discover" element={<Discover />} />
              <Route path="research" element={<Research />} />
              <Route path="reader/:id?" element={<Reader />} />
              <Route path="compare" element={<Compare />} />
              <Route path="evaluation" element={<Evaluation />} />

              <Route path="settings" element={<Settings />} />
              <Route path="*" element={<Empty title="Page unavailable" />} />
            </Route>
          </Routes>
        </Session>
        <Toaster richColors />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
