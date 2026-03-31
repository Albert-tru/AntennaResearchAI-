import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#08111a",
        mint: "#1f9d8b",
        sand: "#f3efe6",
        coral: "#e25f3d"
      }
    }
  },
  plugins: []
};

export default config;
