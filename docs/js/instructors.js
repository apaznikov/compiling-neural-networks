/* For instructors: the button that prints the one-page handout alone. The page's print rules hide
   everything but #handout's box while body has the class print-ho. */
{
const b = document.getElementById('printHo');
if (b) {
  b.addEventListener('click', () => { document.body.classList.add('print-ho'); window.print(); });
  window.addEventListener('afterprint', () => document.body.classList.remove('print-ho'));
}
}
