import type { Metadata } from "next";
import "./y7.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "Uncanny Lab",
  description: "Make a video look slightly wrong. Runs in your browser.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
