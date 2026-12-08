/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        brand: { 50: '#eef5ff', 100: '#d9e8ff', 200: '#bcd7ff', 500: '#2f6fd6', 600: '#1d57b8', 700: '#15458f', 800: '#0f3470', 900: '#0b2a5c' },
        ok: '#16a34a', warn: '#ea8a0c', bad: '#dc2626',
      },
      fontFamily: {
        sans: ['Inter', '"Noto Sans Thai"', 'system-ui', 'sans-serif'],
        thai: ['"Noto Sans Thai"', 'Inter', 'sans-serif'],
      },
    },
  },
  plugins: [],
};
