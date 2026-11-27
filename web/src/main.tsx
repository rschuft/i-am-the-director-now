import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { ModelsGateProvider } from "./ModelsGate";
import "./styles.css";

const root = document.getElementById("root");
if (root) {
  createRoot(root).render(
    <StrictMode>
      <ModelsGateProvider>
        <App />
      </ModelsGateProvider>
    </StrictMode>,
  );
}
