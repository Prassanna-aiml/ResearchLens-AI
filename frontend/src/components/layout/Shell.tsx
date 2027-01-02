import {
  Activity,
  BookOpen,
  ChevronRight,
  Compass,
  FileText,
  FlaskConical,
  GitCompareArrows,
  History,
  LayoutDashboard,
  Menu,
  Moon,
  PanelRight,
  Settings,
  Sun,
} from "lucide-react";
import { Suspense, useEffect, useState, type ReactNode } from "react";
import { Group, Panel, Separator } from "react-resizable-panels";
import {
  Link,
  NavLink,
  Outlet,
  useLocation,
  useNavigate,
} from "react-router-dom";
import RouteBoundary from "../../app/RouteBoundary";
import { paperTitle, useWorkspace } from "../../stores/workspace";
import { Empty, Pending } from "../shared/States";

const navigation = [
  ["/", "Overview", LayoutDashboard],
  ["/library", "Library", BookOpen],
  ["/discover", "Discover", Compass],
  ["/research", "Research", FlaskConical],
  ["/reader", "Paper reader", FileText],
  ["/compare", "Compare", GitCompareArrows],
  ["/evaluation", "Evaluation", Activity],
  ["/settings", "Settings", Settings],
] as const;

export default function Shell({ inspector }: { inspector?: ReactNode }) {
  const [mobileNav, setMobileNav] = useState(false);
  const [desktopNav, setDesktopNav] = useState(true);
  const [desktop, setDesktop] = useState(
    () => matchMedia("(min-width: 1050px)").matches,
  );
  const {
    library,
    selected,
    exchanges,
    activeExchange,
    openExchange,
    inspectorOpen,
    toggleInspector,
    theme,
    setTheme,
  } = useWorkspace();
  const navigate = useNavigate();
  const location = useLocation();
  useEffect(() => {
    const media = matchMedia("(min-width: 1050px)");
    const update = () => setDesktop(media.matches);
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const navigationOpen = desktop ? desktopNav : mobileNav;
  const sidebar = (
    <aside className="sidebar" id="workspace-navigation">
      <nav aria-label="Workspace navigation">
        {navigation.map(([path, label, Icon]) => (
          <NavLink
            key={path}
            to={path}
            end={path === "/"}
            onClick={() => setMobileNav(false)}
          >
            <Icon size={17} />
            {label}
          </NavLink>
        ))}
      </nav>
      <div className="sidebar-section">
        <h2>
          Selected papers <span>{selected.length}</span>
        </h2>
        {selected.length ? (
          library
            .filter((paper) => selected.includes(paper.document_id))
            .map((paper) => (
              <Link
                key={paper.document_id}
                to={`/reader/${paper.document_id}`}
                onClick={() => setMobileNav(false)}
              >
                <FileText size={14} aria-hidden="true" />
                {paperTitle(paper)}
              </Link>
            ))
        ) : (
          <p>Choose papers in the library.</p>
        )}
        {library.length > 0 && (
          <details className="sidebar-catalog">
            <summary>
              <ChevronRight size={14} aria-hidden="true" /> All library papers{" "}
              <span>{library.length}</span>
            </summary>
            <ul className="plain-list sidebar-papers">
              {library.map((paper) => (
                <li key={paper.document_id}>
                  <Link
                    to={`/reader/${paper.document_id}`}
                    onClick={() => setMobileNav(false)}
                  >
                    <FileText size={14} aria-hidden="true" />
                    {paperTitle(paper)}
                  </Link>
                </li>
              ))}
            </ul>
          </details>
        )}
      </div>
      <div className="sidebar-section">
        <h2>Research history</h2>
        {exchanges.length ? (
          exchanges.map((exchange) => (
            <button
              key={exchange.id}
              aria-current={
                activeExchange === exchange.id &&
                location.pathname ===
                  (exchange.mode === "comparison" ? "/compare" : "/research")
                  ? "true"
                  : undefined
              }
              onClick={() => {
                openExchange(exchange.id);
                setMobileNav(false);
                void navigate(
                  exchange.mode === "comparison" ? "/compare" : "/research",
                );
              }}
            >
              <History size={14} aria-hidden="true" />
              {exchange.input.query}
            </button>
          ))
        ) : (
          <p>Your saved research answers appear here.</p>
        )}
      </div>
    </aside>
  );
  const evidence = (
    <aside
      className="inspector"
      id="evidence-inspector"
      aria-label="Evidence inspector"
    >
      <h2>
        <PanelRight size={17} /> Evidence inspector
      </h2>
      {inspector ?? (
        <div className="inspector-empty">
          <BookOpen size={26} strokeWidth={1.45} aria-hidden="true" />
          <Empty title="No evidence selected">
            Open a citation from a research answer to inspect its source.
          </Empty>
        </div>
      )}
    </aside>
  );
  return (
    <div className="app">
      <a className="skip" href="#main-content">
        Skip to content
      </a>
      <header className="topbar">
        <button
          className="icon-button"
          aria-label="Toggle navigation"
          aria-controls="workspace-navigation"
          aria-expanded={navigationOpen}
          onClick={() =>
            desktop ? setDesktopNav(!desktopNav) : setMobileNav(!mobileNav)
          }
        >
          <Menu size={20} />
        </button>
        <Link className="brand" to="/">
          <span className="brand-mark" aria-hidden="true">
            <img src="/favicon.svg" alt="" width="34" height="34" />
          </span>
          <span className="brand-name">
            ResearchLens <span>AI</span>
          </span>
        </Link>
        <div className="top-actions">
          <button
            className="icon-button"
            aria-label={
              theme === "light"
                ? "Switch to dark theme"
                : "Switch to light theme"
            }
            onClick={() => setTheme(theme === "light" ? "dark" : "light")}
          >
            {theme === "light" ? <Moon size={18} /> : <Sun size={18} />}
          </button>
          <button
            className="icon-button"
            aria-label="Toggle evidence inspector"
            aria-controls="evidence-inspector"
            aria-expanded={inspectorOpen}
            onClick={toggleInspector}
          >
            <PanelRight size={19} />
          </button>
        </div>
      </header>
      <Group
        className="workspace"
        orientation={desktop ? "horizontal" : "vertical"}
      >
        {navigationOpen && (
          <Panel
            id="navigation"
            defaultSize={desktop ? 218 : "38%"}
            minSize={desktop ? 175 : "18%"}
            maxSize={desktop ? 320 : "64%"}
          >
            {sidebar}
          </Panel>
        )}
        {navigationOpen && (
          <Separator className="separator" aria-label="Resize navigation" />
        )}
        <Panel id="canvas" minSize={desktop ? 390 : "25%"}>
          <main className="canvas" id="main-content" tabIndex={-1}>
            <RouteBoundary key={location.pathname}>
              <Suspense fallback={<Pending />}>
                <Outlet />
              </Suspense>
            </RouteBoundary>
          </main>
        </Panel>
        {inspectorOpen && (
          <Separator
            className="separator"
            aria-label="Resize evidence inspector"
          />
        )}
        {inspectorOpen && (
          <Panel
            id="inspector"
            defaultSize={desktop ? 310 : "37%"}
            minSize={desktop ? 240 : "18%"}
            maxSize={desktop ? 560 : "60%"}
          >
            {evidence}
          </Panel>
        )}
      </Group>
    </div>
  );
}
