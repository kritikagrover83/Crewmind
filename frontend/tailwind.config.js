/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#070b14',
          900: '#0b1120',
          850: '#111827',
          800: '#161f33',
          700: '#1f2937',
        },
        charcoal: {
          900: '#131722',
          800: '#1b2030',
          700: '#252b3d',
        },
      },
    },
  },
  plugins: [],
}
