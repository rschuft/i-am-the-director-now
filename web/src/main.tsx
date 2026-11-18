import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

// Placeholder; the widescreen player and instruction input arrive in S08.
function App() {
  return (
    <main>
      <h1>I Am the Director Now</h1>
    </main>
  );
}

const root = document.getElementById("root");
if (root) {
  createRoot(root).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
