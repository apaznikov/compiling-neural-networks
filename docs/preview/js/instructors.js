/* For instructors: the button that prints the one-page handout alone. The page's print rules hide
   everything but the handout's box while body has the class print-ho; the box sits in a folded <details>
   (it states Predict answers), which is opened for the print and folded again afterwards. */
{
const b = document.getElementById('printHo'), key = document.getElementById('hoKey');
if (b) {
  let was = null;
  b.addEventListener('click', () => {
    if (key) { was = key.open; key.open = true; }
    document.body.classList.add('print-ho'); window.print();
  });
  window.addEventListener('afterprint', () => {
    document.body.classList.remove('print-ho');
    if (key && was !== null) { key.open = was; was = null; }
  });
}
}
