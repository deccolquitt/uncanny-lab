/** @type {import('next').NextConfig} */
const nextConfig = {
  // Plain static files, so it can be hosted on GitHub Pages.
  output: 'export',
  // On Pages the app lives under /<repo name>. The publish workflow sets this.
  basePath: process.env.NEXT_PUBLIC_BASE_PATH || '',
  trailingSlash: true,
  reactStrictMode: false,
};
export default nextConfig;
