import React from "react";
import { createRoot } from "react-dom/client";
import { createTheme, ThemeProvider } from "@mui/material/styles";
import App from "./App";
import "./styles.css";

const theme = createTheme({
  palette: { mode: "dark", primary: { main: "#b495ff" } },
  typography: { fontFamily: "var(--body-font)" },
});

createRoot(document.getElementById("root")).render(
  <ThemeProvider theme={theme}><App /></ThemeProvider>
);
