import { lazy, Suspense } from "react";
import { QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Toaster } from "sonner";
import { queryClient } from "./app/query";
import Shell from "./components/layout/Shell";
import { Empty, Pending } from "./components/shared/States";
import Overview from "./features/dashboard/Overview";
const Settings = lazy(() => import("./features/settings/Settings"));

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <Suspense fallback={<Pending />}>
          <Routes>
            <Route element={<Shell />}>
              <Route index element={<Overview />} />
              <Route path="settings" element={<Settings />} />
              <Route path="*" element={<Empty title="Page unavailable" />} />
            </Route>
          </Routes>
        </Suspense>
        <Toaster richColors />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
