import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#F7F8FA",
        surface: "#FFFFFF",
        subtle: "#F2F4F7",
        navy: {
          DEFAULT: "#172B4D",
          hover: "#223A63",
        },
        body: "#243247",
        muted: "#687386",
        border: {
          DEFAULT: "#E5E9F0",
          strong: "#CBD3DF",
        },
        bronze: "#B58A52",
        success: {
          DEFAULT: "#25836B",
          bg: "#EEF6F3",
        },
        danger: {
          DEFAULT: "#C44D4D",
          bg: "#FBEEEE",
        },
        warning: {
          bg: "#FBF7F1",
        },
      },
      fontFamily: {
        sans: ["var(--font-inter)", "var(--font-devanagari)", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};

export default config;
