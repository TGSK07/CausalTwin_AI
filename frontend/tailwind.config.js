/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ct: {
          bg: '#F4F5F7',
          surface: '#FFFFFF',
          border: '#E5E7EB',
          ink: '#14171D',
          muted: '#6B7280',
          sage: '#D5E5E2',
          yellow: '#FEE5A5',
          pink: '#FAD4EC',
          lavender: '#D8CEF4',
        },
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
    },
  },
  plugins: [],
};
