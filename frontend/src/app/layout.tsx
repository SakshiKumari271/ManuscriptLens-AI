import type { Metadata } from "next";
import { Inter, Noto_Sans_Devanagari } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const devanagari = Noto_Sans_Devanagari({
  subsets: ["devanagari"],
  weight: ["400", "500", "600"],
  variable: "--font-devanagari",
  display: "swap",
});

export const metadata: Metadata = {
  title: "ManuscriptLens — Digital Manuscript Intelligence",
  description:
    "Scholarly document intelligence platform combining OpenCV preprocessing, Hindi/Devanagari EasyOCR, multi-document FAISS RAG, Groq LLM synthesis, and CER/WER OCR evaluation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${devanagari.variable}`}>
      <body className="font-sans bg-canvas text-body min-h-screen">{children}</body>
    </html>
  );
}
