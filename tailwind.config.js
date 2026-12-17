/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        court: {
          50: "#eef4ff",
          500: "#2858a8",
          700: "#1c3f7a",
          900: "#0f2347",
        },
        swe: {
          gold: "#facc15",
          blue: "#005293",
        },
      },
    },
  },
  plugins: [],
};
