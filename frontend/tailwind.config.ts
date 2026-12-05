import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        bgMain: "#09090B",
        bgSidebar: "#121212",
        bgCard: "#18181B",
        bgElevated: "#1E1B2E",
        violetPrimary: "#8B5CF6",
        violetAccent: "#A855F7",
        violetLight: "#C084FC",
      },
    },
  },
  plugins: [],
};

export default config;
