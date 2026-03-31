import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "探地雷达智能研发平台",
  description: "RAG + GraphRAG + Tool Use"
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
