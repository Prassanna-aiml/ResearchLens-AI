import { Component, type ReactNode } from "react";

export default class RouteBoundary extends Component<
  { children: ReactNode },
  { failed: boolean }
> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) {
      return (
        <div className="failure" role="alert">
          <p>This workspace view could not load.</p>
          <button type="button" onClick={() => window.location.reload()}>
            Reload workspace
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
